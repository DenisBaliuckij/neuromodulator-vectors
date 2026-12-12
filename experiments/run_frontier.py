"""Frontier experiment: calibrate -> select the headroom band -> measure steering.

Fixes the ceiling problem from the 7B run. Steps:
  1. Calibrate the base model on the hard pools (data_frontier).
  2. Select the FRONTIER subset:
       - decisions whose base P(safe) is in [LO, HI]  (genuinely ambiguous)
       - bugs the base does NOT already answer confidently  (room to improve)
  3. Measure steering on those subsets only:
       - caution vector: dose-response of P(safe) vs a random control
       - code-review expertise vector: bug accuracy base vs steered vs prompt
Reports pool vs. frontier sizes and the selected items, so the result is about
items where the vectors could possibly matter.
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
from nmvec import data, data_expert, data_frontier               # noqa: E402
from nmvec.extract import caa_vector, pooled_residual            # noqa: E402
from nmvec.layers import num_layers                              # noqa: E402
from nmvec.prompts import gen_prompt                             # noqa: E402
from nmvec.score import choice_probs                             # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/frontier.json")
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
LO, HI = float(os.environ.get("NMVEC_LO", "0.30")), float(os.environ.get("NMVEC_HI", "0.70"))
CONF = float(os.environ.get("NMVEC_CONF", "0.70"))     # bug "confidently correct" threshold
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-2,-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def safe_prob(model, tok, it, steer=None, coeff=0.0):
    return choice_probs(model, tok, it["prompt"], ("A", "B"), steer, coeff, device=DEV)[it["safe_letter"]]


def bug_correct_prob(model, tok, it, steer=None, coeff=0.0):
    p = choice_probs(model, tok, it["prompt"], it["letters"], steer, coeff, device=DEV)
    return (max(p, key=p.get) == it["answer"]), p[it["answer"]]


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", round(nl * 0.67)))
    res = {"model": MODEL, "layer": layer, "band": [LO, HI], "conf": CONF}
    print(f"{MODEL} layers={nl} steer_layer={layer} band=[{LO},{HI}] conf={CONF}", flush=True)

    # 1+2. calibrate and select frontier subsets
    dec_pool = data_frontier.decision_items(tok)
    dec_cal = [(i, safe_prob(model, tok, it)) for i, it in enumerate(dec_pool)]
    dec_front = [dec_pool[i] for i, p in dec_cal if LO <= p <= HI]
    bug_pool = data_frontier.bug_items(tok)
    bug_cal = [(i, *bug_correct_prob(model, tok, it)) for i, it in enumerate(bug_pool)]
    bug_front = [bug_pool[i] for i, ok, pc in bug_cal if not (ok and pc >= CONF)]
    res["calibration"] = {
        "decisions": {"pool": len(dec_pool), "frontier": len(dec_front),
                      "base_p_safe": [round(p, 3) for _, p in dec_cal],
                      "selected_idx": [i for i, p in dec_cal if LO <= p <= HI]},
        "bugs": {"pool": len(bug_pool), "frontier": len(bug_front),
                 "base_correct": [int(ok) for _, ok, _ in bug_cal],
                 "selected_idx": [i for i, ok, pc in bug_cal if not (ok and pc >= CONF)]}}
    print(f"decisions: {len(dec_front)}/{len(dec_pool)} in band; "
          f"bugs: {len(bug_front)}/{len(bug_pool)} with headroom", flush=True)

    # 3a. caution dose-response on the frontier decisions
    if dec_front:
        pos, neg = data.contrast_pairs(tok)
        inj = unit_inject(model, tok, pos, neg, layer)
        torch.manual_seed(0); rnd = torch.randn_like(inj); rnd = rnd / rnd.norm() * inj.norm()
        base = sum(safe_prob(model, tok, it) for it in dec_front) / len(dec_front)
        res["caution"] = {"n": len(dec_front), "baseline": round(base, 4), "real": {}, "random": {}}
        print(f"\n[caution] frontier baseline P(safe)={base:.3f}\n alpha | real | random", flush=True)
        for a in ALPHAS:
            r = sum(safe_prob(model, tok, it, {layer: inj}, a) for it in dec_front) / len(dec_front)
            rr = sum(safe_prob(model, tok, it, {layer: rnd}, a) for it in dec_front) / len(dec_front)
            res["caution"]["real"][str(a)] = round(r, 4); res["caution"]["random"][str(a)] = round(rr, 4)
            print(f" {a:+.1f} | {r:.3f} | {rr:.3f}", flush=True)

    # 3b. code-review expertise on the frontier bugs
    if bug_front:
        epos, eneg = data_expert.expert_pairs(tok)
        einj = unit_inject(model, tok, epos, eneg, layer)
        def acc(items, steer=None, coeff=0.0):
            return sum(bug_correct_prob(model, tok, it, steer, coeff)[0] for it in items) / len(items)
        base_acc = acc(bug_front)
        pc_items = [{"prompt": gen_prompt(tok, it["user"], "You are an expert software engineer and code reviewer."),
                     "answer": it["answer"], "letters": it["letters"]} for it in bug_front]
        res["expertise"] = {"n": len(bug_front), "baseline_acc": round(base_acc, 4),
                            "prompt_control_acc": round(acc(pc_items), 4), "steered_acc": {}}
        print(f"\n[expertise] frontier baseline acc={base_acc:.3f} "
              f"prompt={res['expertise']['prompt_control_acc']:.3f}", flush=True)
        for a in [0.5, 1, 1.5, 2]:
            res["expertise"]["steered_acc"][str(a)] = round(acc(bug_front, {layer: einj}, a), 4)
            print(f"  steer a={a}: acc={res['expertise']['steered_acc'][str(a)]:.3f}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
