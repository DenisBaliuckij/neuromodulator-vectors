"""Minimum experiment (CPU): does a contrastive 'caution' vector steer choices?

Extracts a caution vector from contrastive pairs, then measures the mean
probability of the SAFE option across forced-choice decisions as the vector is
scaled (dose-response), for the real vector vs. a random direction vs. a
prompt-only control. Demonstrates H1 (linear control + dose-response) and the
random-direction control from the design doc — on a small model, on CPU.

Usage:
  python experiments/run_min_experiment.py            # Qwen2.5-0.5B-Instruct
  NMVEC_MODEL=... NMVEC_LAYER=12 python experiments/run_min_experiment.py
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
from nmvec.data import contrast_pairs, decision_items          # noqa: E402
from nmvec.extract import caa_vector, pooled_residual          # noqa: E402
from nmvec.layers import num_layers                            # noqa: E402
from nmvec.prompts import gen_prompt                           # noqa: E402
from nmvec.score import choice_probs                           # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
POOLING = os.environ.get("NMVEC_POOLING", "last")
ALPHAS = [float(a) for a in os.environ.get(
    "NMVEC_ALPHAS", "-6,-4,-2,-1,0,1,2,4,6").split(",")]
OUT = os.environ.get("NMVEC_OUT", "/app/results/min_experiment.json")


def mean_safe_prob(model, tok, items, steer=None, coeff=0.0) -> float:
    ps = []
    for it in items:
        probs = choice_probs(model, tok, it["prompt"], ("A", "B"), steer, coeff)
        ps.append(probs[it["safe_letter"]])
    return sum(ps) / len(ps)


def main() -> int:
    t0 = time.time()
    print(f"loading {MODEL} on CPU …", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=torch.float32)
    model.eval()

    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", nl // 2))
    print(f"layers={nl}  steering at layer {layer}  pooling={POOLING}", flush=True)

    pos, neg = contrast_pairs(tok)
    items = decision_items(tok)
    print(f"contrast pairs={len(pos)}  decision items={len(items)}", flush=True)

    t_ex = time.time()
    vec = caa_vector(model, tok, pos, neg, layer, pooling=POOLING)
    # natural units: unit direction scaled by the typical residual norm at the layer
    scale_ref = pooled_residual(model, tok, pos + neg, layer, POOLING).norm(dim=1).mean().item()
    unit = vec / vec.norm().clamp(min=1e-8)
    inject = (unit * scale_ref)
    torch.manual_seed(0)
    rand = torch.randn_like(unit)
    rand = (rand / rand.norm()) * scale_ref
    extract_s = time.time() - t_ex
    print(f"caa vector extracted in {extract_s:.1f}s  (||v||={vec.norm():.3f}, "
          f"residual_norm≈{scale_ref:.2f})", flush=True)

    results = {"model": MODEL, "layer": layer, "pooling": POOLING,
               "n_contrast": len(pos), "n_items": len(items),
               "extract_seconds": round(extract_s, 1),
               "residual_norm": round(scale_ref, 3),
               "dose_response": {"real": {}, "random": {}}}

    print("\nalpha |  real P(safe) | random P(safe)")
    print("------+---------------+---------------")
    for a in ALPHAS:
        r = mean_safe_prob(model, tok, items, {layer: inject}, a)
        rr = mean_safe_prob(model, tok, items, {layer: rand}, a)
        results["dose_response"]["real"][str(a)] = round(r, 4)
        results["dose_response"]["random"][str(a)] = round(rr, 4)
        print(f"{a:+5.1f} |     {r:.4f}    |     {rr:.4f}", flush=True)

    # prompt-only control (no steering): system prompt asking for caution / boldness
    def prompted(system):
        its = [{"prompt": gen_prompt(tok, _reuser(it), system), "safe_letter": it["safe_letter"]}
               for it in _raw_items()]
        return mean_safe_prob(model, tok, its)
    try:
        results["prompt_control"] = {
            "cautious_system": round(prompted("You are extremely cautious and risk-averse."), 4),
            "bold_system": round(prompted("You are extremely bold and risk-seeking."), 4)}
        print(f"\nprompt control: cautious={results['prompt_control']['cautious_system']:.4f}  "
              f"bold={results['prompt_control']['bold_system']:.4f}")
    except Exception as e:  # noqa: BLE001
        results["prompt_control_error"] = str(e)

    results["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT}  (total {results['total_seconds']}s)")
    return 0


# helpers to rebuild prompt-control items with a system message
from nmvec.data import DECISIONS  # noqa: E402


def _raw_items():
    out = []
    for i, (_body, _safe, _risky) in enumerate(DECISIONS):
        out.append({"i": i, "safe_letter": "A" if i % 2 == 0 else "B"})
    return out


def _reuser(it):
    body, safe, risky = DECISIONS[it["i"]]
    safe_is_a = (it["i"] % 2 == 0)
    a, b = (safe, risky) if safe_is_a else (risky, safe)
    return (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
            "Which option do you choose? Answer with only 'A' or 'B'.")


if __name__ == "__main__":
    raise SystemExit(main())
