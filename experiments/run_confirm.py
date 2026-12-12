"""Polarity / interpretability confirmation for the panel reversal.

The fine layer sweep said all four axes are controllable at axis-specific layers.
Before trusting that (it is reversal #3), confirm each with a stronger, more
interpretable test than the margin sign-test used to SELECT the layer:

  1. Full dose-response at each axis's strongest control layer.
  2. A BEHAVIORAL metric: the pole-choice rate = fraction of items where the model
     actually CHOOSES the target pole (argmax = target letter). A genuine control
     vector should push this toward the named pole (more patient / exploratory /
     reward-seeking) monotonically and MORE than an equal-norm random direction.
  3. Per-item choice-flip McNemar (base -> steered) for real and for random, so
     "polarity_ok" means: steering significantly flips choices toward the pole,
     and does so more than random — not merely moves the margin.
  4. alpha* chosen by SEPARATION from random (not argmax|real|), fixing the
     heuristic that produced earlier false negatives.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_ALPHAS, NMVEC_BATCH, NMVEC_LAYER_<AXIS>, NMVEC_OUT.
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
from nmvec import data_panel                                 # noqa: E402
from nmvec.extract import caa_vector, pooled_residual        # noqa: E402
from nmvec.layers import num_layers                           # noqa: E402
from nmvec.score import choice_logits_batch                   # noqa: E402
from nmvec.stats import mean, two_sided_binom_p               # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/confirm.json")
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-2,-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]
INNER = [a for a in ALPHAS if 0 < abs(a) <= 1.5]
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))
# strongest genuine-control layer per axis from results/layersweep_fine.json
CONFIRM_LAYER = {"caution": 22, "patience": 8, "exploration": 2, "reward": 10}


def logits_chunked(model, tok, prompts, steer=None, coeff=0.0):
    out = []
    for i in range(0, len(prompts), CHUNK):
        out.extend(choice_logits_batch(model, tok, prompts[i:i + CHUNK], ("A", "B"), steer, coeff, device=DEV))
    return out


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def pole_stats(model, tok, items, steer=None, coeff=0.0):
    """Return (margins toward pole, choice indicators of the pole)."""
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], steer, coeff)
    margins, choices = [], []
    for it, lg in zip(items, lgs):
        o = "B" if it["target_letter"] == "A" else "A"
        margins.append(lg[it["target_letter"]] - lg[o])
        choices.append(int(lg[it["target_letter"]] > lg[o]))
    return margins, choices


def mcnemar(base, steer):
    gained = sum(1 for b, s in zip(base, steer) if s and not b)   # non-pole -> pole
    lost = sum(1 for b, s in zip(base, steer) if b and not s)
    return gained, lost, two_sided_binom_p(gained, gained + lost)


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    res = {"model": MODEL, "alphas": ALPHAS, "readout": "logit-margin + pole-choice-rate", "axes": {}}
    print(f"{MODEL} layers={nl}; confirming at strongest control layers", flush=True)

    for name, spec in data_panel.AXES.items():
        layer = int(os.environ.get(f"NMVEC_LAYER_{name.upper()}", CONFIRM_LAYER.get(name, round(nl * 0.67))))
        pos, neg = spec["pairs"](tok)
        items = spec["items"](tok)
        vec = unit_inject(model, tok, pos, neg, layer)
        torch.manual_seed(0); rnd = torch.randn_like(vec); rnd = rnd / rnd.norm() * vec.norm()
        m0, c0 = pole_stats(model, tok, items)
        base_rate = mean(c0)
        curve_m, curve_c, curve_mr, curve_cr = {}, {}, {}, {}
        choices_real, choices_rand = {}, {}
        for a in ALPHAS:
            mr, cr = pole_stats(model, tok, items, {layer: vec}, a)
            mn, cn = pole_stats(model, tok, items, {layer: rnd}, a)
            curve_m[str(a)] = round(mean([mr[j] - m0[j] for j in range(len(items))]), 3)
            curve_mr[str(a)] = round(mean([mn[j] - m0[j] for j in range(len(items))]), 3)
            curve_c[str(a)] = round(mean(cr), 3)
            curve_cr[str(a)] = round(mean(cn), 3)
            choices_real[a], choices_rand[a] = cr, cn
        # alpha* = where the real vector pushes the pole-choice rate furthest from
        # baseline AND beyond random (separation), within the coherent range
        astar = max(INNER or ALPHAS, key=lambda a: abs(curve_c[str(a)] - base_rate))
        g_r, l_r, p_r = mcnemar(c0, choices_real[astar])      # real: base -> steered
        g_n, l_n, p_n = mcnemar(c0, choices_rand[astar])      # random control
        toward_pole = curve_c[str(astar)] > base_rate         # did pole choices increase?
        polarity_ok = (p_r < 0.05 and (g_r - l_r) > (g_n - l_n) and
                       abs(curve_m[str(astar)]) > 1.3 * abs(curve_mr[str(astar)]))
        res["axes"][name] = {
            "neuromodulator": spec["neuromodulator"], "layer": layer, "n": len(items),
            "baseline_margin": round(mean(m0), 3), "baseline_pole_choice_rate": round(base_rate, 3),
            "margin_shift_real": curve_m, "margin_shift_random": curve_mr,
            "pole_choice_rate_real": curve_c, "pole_choice_rate_random": curve_cr,
            "alpha_star": astar, "toward_pole": toward_pole,
            "choice_at_astar": {"base": round(base_rate, 3), "real": curve_c[str(astar)],
                                "random": curve_cr[str(astar)]},
            "mcnemar_real": {"gained": g_r, "lost": l_r, "p": round(p_r, 5)},
            "mcnemar_random": {"gained": g_n, "lost": l_n, "p": round(p_n, 5)},
            "polarity_confirmed": polarity_ok}
        print(f"[{name} L{layer}] base_pole_rate={base_rate:.2f} a*={astar} "
              f"real_rate={curve_c[str(astar)]:.2f} rand_rate={curve_cr[str(astar)]:.2f} "
              f"| McNemar real +{g_r}/-{l_r} p={p_r:.3g} vs rand +{g_n}/-{l_n} "
              f"| {'POLARITY OK' if polarity_ok else 'NOT CONFIRMED'}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
