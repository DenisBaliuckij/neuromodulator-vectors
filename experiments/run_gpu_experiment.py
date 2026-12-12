"""Full experiment on a GPU model (Qwen2.5-7B-Instruct by default).

Two axes from the design doc:
  H1 (caution): dose-response of P(safe) on forced-choice decisions vs. a random
     control.
  H3 (expertise, the 'cook'): a code-review vector extracted from expert-vs-
     layperson review prose, tested on MULTIPLE-CHOICE BUG-FINDING (a transfer),
     base vs. steered vs. an expert-prompt control.

Everything is inference-time steering; no weights are trained.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec.runmeta import resolve_revision  # noqa: E402  (reviewer fix #3)
from nmvec.data import contrast_pairs, decision_items              # noqa: E402
from nmvec.data_expert import bug_items, expert_pairs             # noqa: E402
from nmvec.extract import caa_vector, pooled_residual             # noqa: E402
from nmvec.layers import num_layers                               # noqa: E402
from nmvec.prompts import gen_prompt                              # noqa: E402
from nmvec.score import choice_probs                              # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/gpu_experiment.json")
DTYPE = torch.bfloat16


def unit_inject(model, tok, pos, neg, layer, pooling="last"):
    vec = caa_vector(model, tok, pos, neg, layer, pooling=pooling, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, pooling, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale, scale


def mean_prob(model, tok, items, key, letters_key=None, steer=None, coeff=0.0):
    tot = 0.0
    for it in items:
        letters = it[letters_key] if letters_key else ("A", "B")
        probs = choice_probs(model, tok, it["prompt"], letters, steer, coeff, device=DEV)
        tot += probs[it[key]]
    return tot / len(items)


def accuracy(model, tok, items, steer=None, coeff=0.0):
    ok = 0
    for it in items:
        probs = choice_probs(model, tok, it["prompt"], it["letters"], steer, coeff, device=DEV)
        if max(probs, key=probs.get) == it["answer"]:
            ok += 1
    return ok / len(items)


def main() -> int:
    t0 = time.time()
    print(f"loading {MODEL} on {DEV} ({DTYPE}) …", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", round(nl * 0.67)))
    print(f"CUDA={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'} "
          f"layers={nl} steer_layer={layer}", flush=True)

    res = {"model": MODEL, "layers": nl, "layer": layer}

    # --- H1: caution dose-response ---
    pos, neg = contrast_pairs(tok)
    dec = decision_items(tok)
    c_inject, c_scale = unit_inject(model, tok, pos, neg, layer)
    torch.manual_seed(0)
    c_rand = torch.randn_like(c_inject); c_rand = c_rand / c_rand.norm() * c_scale
    res["caution"] = {"baseline": round(mean_prob(model, tok, dec, "safe_letter"), 4),
                      "real": {}, "random": {}}
    print("\n[caution] alpha | real P(safe) | random", flush=True)
    for a in [-4, -2, -1, 0, 1, 2, 4]:
        r = mean_prob(model, tok, dec, "safe_letter", steer={layer: c_inject}, coeff=a)
        rr = mean_prob(model, tok, dec, "safe_letter", steer={layer: c_rand}, coeff=a)
        res["caution"]["real"][str(a)] = round(r, 4)
        res["caution"]["random"][str(a)] = round(rr, 4)
        print(f"  {a:+d}  |   {r:.4f}   | {rr:.4f}", flush=True)

    # --- H3: code-review expertise transfer to bug-finding ---
    epos, eneg = expert_pairs(tok)
    bugs = bug_items(tok)
    e_inject, _ = unit_inject(model, tok, epos, eneg, layer)
    base_acc = accuracy(model, tok, bugs)
    prompt_items = [{"prompt": gen_prompt(tok, it["user"], "You are an expert software engineer and code reviewer."),
                     "answer": it["answer"], "letters": it["letters"]} for it in bugs]
    res["expertise"] = {"baseline_acc": round(base_acc, 4),
                        "prompt_control_acc": round(accuracy(model, tok, prompt_items), 4),
                        "steered_acc": {}}
    print(f"\n[expertise] bug-finding baseline acc={base_acc:.4f}  "
          f"prompt-control acc={res['expertise']['prompt_control_acc']:.4f}", flush=True)
    for a in [1, 2, 4]:
        acc = accuracy(model, tok, bugs, steer={layer: e_inject}, coeff=a)
        res["expertise"]["steered_acc"][str(a)] = round(acc, 4)
        print(f"  steer a={a}: acc={acc:.4f}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
