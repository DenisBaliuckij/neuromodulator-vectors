"""Layer-sweep diagnostic: is caution special, or was layer 19 wrong for the
other axes?

For caution (positive control) + the three panel axes, extract the CAA vector at
several layers and test, per layer, whether it moves the target-pole margin more
than an equal-norm random direction (per-item sign test at the better of a=+/-1).
If a panel axis shows above-random control at SOME layer, the panel lives and 19
was a bad pick; if every axis stays null at every layer while caution is
significant throughout, caution is genuinely special.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYERS, NMVEC_ALPHAS, NMVEC_BATCH, NMVEC_OUT.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import data, data_graded, data_panel            # noqa: E402
from nmvec.extract import caa_vector, pooled_residual       # noqa: E402
from nmvec.layers import num_layers                          # noqa: E402
from nmvec.score import choice_logits_batch                  # noqa: E402
from nmvec.stats import mean, sign_test                      # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/layersweep.json")
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-1,1").split(",")]
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))
CAUTION_N = int(os.environ.get("NMVEC_CAUTION_N", "48"))    # subsample for speed


def logits_chunked(model, tok, prompts, letters, steer=None, coeff=0.0):
    out = []
    for i in range(0, len(prompts), CHUNK):
        out.extend(choice_logits_batch(model, tok, prompts[i:i + CHUNK], letters, steer, coeff, device=DEV))
    return out


def margins(model, tok, items, steer=None, coeff=0.0):
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], ("A", "B"), steer, coeff)
    return [lg[it["t"]] - lg["B" if it["t"] == "A" else "A"] for it, lg in zip(items, lgs)]


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def build_axes(tok):
    # normalize every axis to items with key "t" = target letter
    cau = data_graded.decision_items(tok)[:CAUTION_N]
    cau = [{"prompt": it["prompt"], "t": it["safe_letter"]} for it in cau]
    axes = {"caution": {"nm": "serotonin? no -- risk/caution (positive control)",
                        "pairs": data.contrast_pairs(tok), "items": cau}}
    for name, spec in data_panel.AXES.items():
        items = [{"prompt": it["prompt"], "t": it["target_letter"]} for it in spec["items"](tok)]
        axes[name] = {"nm": spec["neuromodulator"], "pairs": spec["pairs"](tok), "items": items}
    return axes


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    default_layers = ",".join(str(int(round(nl * f))) for f in (0.2, 0.35, 0.5, 0.65, 0.8, 0.9))
    layers = [int(x) for x in os.environ.get("NMVEC_LAYERS", default_layers).split(",")]
    res = {"model": MODEL, "num_layers": nl, "layers": layers, "alphas": ALPHAS, "axes": {}}
    print(f"{MODEL} layers={nl} sweep={layers} alphas={ALPHAS}", flush=True)

    axes = build_axes(tok)
    for name, ax in axes.items():
        items = ax["items"]
        pos, neg = ax["pairs"]
        res["axes"][name] = {"neuromodulator": ax["nm"], "n": len(items), "by_layer": {}}
        best = None
        for L in layers:
            vec = unit_inject(model, tok, pos, neg, L)
            torch.manual_seed(0); rnd = torch.randn_like(vec); rnd = rnd / rnd.norm() * vec.norm()
            m0 = margins(model, tok, items)
            cand = []
            for a in ALPHAS:
                dr = [x - y for x, y in zip(margins(model, tok, items, {L: vec}, a), m0)]
                dn = [x - y for x, y in zip(margins(model, tok, items, {L: rnd}, a), m0)]
                cand.append((a, dr, dn))
            a, dr, dn = max(cand, key=lambda c: abs(mean(c[1])))   # alpha with biggest real move
            direction = 1.0 if mean(dr) >= 0 else -1.0
            wins, trials, p = sign_test([direction * (dr[j] - dn[j]) for j in range(len(items))])
            # GENUINE control requires the real vector to move the margin MORE
            # than random (|real|>|random|), not merely differ from it: a sign
            # test can fire when RANDOM moves more than real (an anti-effect).
            genuine = p < 0.05 and abs(mean(dr)) > 1.3 * abs(mean(dn))
            rec = {"m0": round(mean(m0), 3), "alpha": a, "mean_real": round(mean(dr), 3),
                   "mean_random": round(mean(dn), 3), "wins": wins, "trials": trials, "p": round(p, 6),
                   "genuine_control": genuine}
            res["axes"][name]["by_layer"][str(L)] = rec
            # rank genuine-control layers first, then by p
            key = (0 if genuine else 1, p)
            if best is None or key < best[0]:
                best = (key, L, rec)
            print(f"  [{name} L{L}] m0={rec['m0']} a={a} |real|={abs(mean(dr)):.2f} "
                  f"|rand|={abs(mean(dn)):.2f} {wins}/{trials} p={p:.3g} "
                  f"{'CONTROL' if genuine else 'null'}", flush=True)
        any_control = [L for L, r in res["axes"][name]["by_layer"].items() if r["genuine_control"]]
        res["axes"][name]["genuine_control_layers"] = any_control
        res["axes"][name]["best_layer"] = {"layer": best[1], **best[2]}
        print(f"[{name}] genuine-control layers: {any_control or 'NONE'}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
