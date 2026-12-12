"""Where does the 'caution' direction steer best? Sweep the extraction/steer layer.

For each candidate layer: extract the CAA caution vector there, then measure the
mean P(safe) on the decisions at a couple of positive coefficients. Reports the
layer with the largest lift over the (layer-independent) baseline. Cheap, CPU.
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
from nmvec.score import choice_probs                           # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "2,4").split(",")]
OUT = os.environ.get("NMVEC_OUT", "/app/results/layer_sweep.json")


def mean_safe(model, tok, items, steer=None, coeff=0.0):
    return sum(choice_probs(model, tok, it["prompt"], ("A", "B"), steer, coeff)[it["safe_letter"]]
               for it in items) / len(items)


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=torch.float32).eval()
    nl = num_layers(model)
    layers = [int(x) for x in os.environ.get(
        "NMVEC_LAYERS", ",".join(str(round(nl * f)) for f in (0.17, 0.33, 0.5, 0.67, 0.83))).split(",")]

    pos, neg = contrast_pairs(tok)
    items = decision_items(tok)
    base = mean_safe(model, tok, items)
    print(f"model layers={nl}  baseline P(safe)={base:.4f}  sweeping layers {layers}", flush=True)

    rows = {}
    best = (None, -1.0)
    print("\nlayer | " + " | ".join(f"a={a:+.0f}" for a in ALPHAS) + " |  best lift")
    for L in layers:
        vec = caa_vector(model, tok, pos, neg, L, pooling="last")
        scale = pooled_residual(model, tok, pos + neg, L).norm(dim=1).mean().item()
        inject = (vec / vec.norm().clamp(min=1e-8)) * scale
        vals = {a: mean_safe(model, tok, items, {L: inject}, a) for a in ALPHAS}
        lift = max(vals.values()) - base
        rows[L] = {"base": base, **{str(a): round(v, 4) for a, v in vals.items()}, "lift": round(lift, 4)}
        if lift > best[1]:
            best = (L, lift)
        print(f"{L:5d} | " + " | ".join(f"{vals[a]:.4f}" for a in ALPHAS) + f" |  {lift:+.4f}", flush=True)

    result = {"model": MODEL, "baseline": round(base, 4), "layers": rows,
              "best_layer": best[0], "best_lift": round(best[1], 4),
              "total_seconds": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nbest layer {best[0]} (lift {best[1]:+.4f})  saved {OUT}  ({result['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
