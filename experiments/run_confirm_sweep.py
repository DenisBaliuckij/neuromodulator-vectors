"""Behavioral confirmation SWEEP across layers for a single axis.

run_confirm.py tests one layer per axis. But the Qwen result taught us that
the strongest-MARGIN layer need not be the strongest-BEHAVIORAL layer
(caution's top margin layer L22 was behaviorally inert; its real control was
at L19). So to settle whether an axis behaviorally controls on a new model we
must sweep layers with the behavioral readout, not trust the margin sweep's
pick.

For each layer this reports, for the chosen axis (default caution):
  * baseline pole-choice rate,
  * the full pole-choice-rate dose-response for the real vector and for an
    equal-norm random direction,
  * alpha* = the coefficient where the real vector separates the pole-choice
    rate furthest from baseline (within the coherent |a|<=1.5 range),
  * per-item choice-flip McNemar (base -> steered) for real and random,
  * polarity_confirmed = McNemar p<0.05 AND real (gained-lost) > random's AND
    |margin shift real| > 1.3 |margin shift random| at alpha*.

Env: NMVEC_MODEL, NMVEC_AXIS, NMVEC_LAYERS, NMVEC_DEVICE, NMVEC_ALPHAS,
NMVEC_BATCH, NMVEC_N (subsample items; 0=all), NMVEC_OUT.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import data_graded, data_panel                    # noqa: E402
from nmvec.extract import caa_vector, pooled_residual        # noqa: E402
from nmvec.layers import num_layers                           # noqa: E402
from nmvec.score import choice_logits_batch                   # noqa: E402
from nmvec.stats import mean, two_sided_binom_p               # noqa: E402
from nmvec.peritem import PerItemLog                          # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
AXIS = os.environ.get("NMVEC_AXIS", "caution")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/confirm_sweep.json")
PERITEM = os.environ.get("NMVEC_PERITEM", OUT[:-5] + "_peritem.csv" if OUT.endswith(".json") else OUT + "_peritem.csv")
SEED = int(os.environ.get("NMVEC_SEED", "0"))
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-1.5,-1,-0.5,0,0.5,1,1.5").split(",")]
INNER = [a for a in ALPHAS if 0 < abs(a) <= 1.5]
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))
N = int(os.environ.get("NMVEC_N", "0"))
# Mistral caution margin-control layers [2,14,20,22,24] plus mid layers, since
# the behavioral layer may differ from the margin layer (the Qwen lesson).
DEFAULT_LAYERS = "2,10,14,16,18,20,22,24"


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
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layers = [int(x) for x in os.environ.get("NMVEC_LAYERS", DEFAULT_LAYERS).split(",")]

    spec = data_panel.AXES[AXIS]
    pos, neg = spec["pairs"](tok)   # vector direction: unchanged
    # NMVEC_ITEMS=risky swaps ONLY the eval items for risk-tempting gambles whose
    # baseline safe-rate is low, giving headroom for a *toward-safe* demonstration.
    item_source = os.environ.get("NMVEC_ITEMS", "")
    if item_source == "risky" and AXIS == "caution":
        items = [{"prompt": it["prompt"], "target_letter": it["safe_letter"]}
                 for it in data_graded.risky_decision_items(tok)]
    else:
        items = spec["items"](tok)
    if N and N < len(items):
        items = items[::max(1, len(items) // N)][:N]   # strided (keeps A/B balance)

    res = {"model": MODEL, "axis": AXIS, "neuromodulator": spec["neuromodulator"],
           "items": item_source or "default", "num_layers": nl, "layers": layers,
           "alphas": ALPHAS, "n": len(items),
           "readout": "pole-choice-rate + McNemar (behavioral)", "by_layer": {}}
    print(f"{MODEL} layers={nl} | behavioral sweep axis={AXIS} n={len(items)} "
          f"layers={layers}", flush=True)

    confirmed = []
    plog = PerItemLog()
    for layer in layers:
        vec = unit_inject(model, tok, pos, neg, layer)
        torch.manual_seed(SEED); rnd = torch.randn_like(vec); rnd = rnd / rnd.norm() * vec.norm()
        m0, c0 = pole_stats(model, tok, items)
        base_rate = mean(c0)
        curve_c, curve_cr, curve_m, curve_mr = {}, {}, {}, {}
        choices_real, choices_rand = {}, {}
        margins_real, margins_rand = {}, {}
        for a in ALPHAS:
            mr, cr = pole_stats(model, tok, items, {layer: vec}, a)
            mn, cn = pole_stats(model, tok, items, {layer: rnd}, a)
            curve_c[str(a)] = round(mean(cr), 3)
            curve_cr[str(a)] = round(mean(cn), 3)
            curve_m[str(a)] = round(mean([mr[j] - m0[j] for j in range(len(items))]), 3)
            curve_mr[str(a)] = round(mean([mn[j] - m0[j] for j in range(len(items))]), 3)
            choices_real[a], choices_rand[a] = cr, cn
            margins_real[a], margins_rand[a] = mr, mn
        astar = max(INNER or ALPHAS, key=lambda a: abs(curve_c[str(a)] - base_rate))
        g_r, l_r, p_r = mcnemar(c0, choices_real[astar])
        g_n, l_n, p_n = mcnemar(c0, choices_rand[astar])
        confirmed_here = (p_r < 0.05 and (g_r - l_r) > (g_n - l_n) and
                          abs(curve_m[str(astar)]) > 1.3 * abs(curve_mr[str(astar)]))
        for j, it in enumerate(items):
            tl = it.get("target_letter", ""); oth = "B" if tl == "A" else "A"
            bm, rm, nm = m0[j], margins_real[astar][j], margins_rand[astar][j]
            plog.add(model=MODEL, checkpoint=MODEL, axis=AXIS, neuromodulator=spec["neuromodulator"],
                     layer=layer, seed=SEED, split="eval", item_id=j, alpha=astar, target_letter=tl,
                     baseline_margin=round(bm, 4), real_margin=round(rm, 4), random_margin=round(nm, 4),
                     prompt_margin="", real_shift=round(rm - bm, 4), random_shift=round(nm - bm, 4),
                     baseline_choice=tl if c0[j] else oth,
                     real_choice=tl if choices_real[astar][j] else oth,
                     random_choice=tl if choices_rand[astar][j] else oth, is_alpha_star=1)
        res["by_layer"][str(layer)] = {
            "baseline_pole_choice_rate": round(base_rate, 3),
            "pole_choice_rate_real": curve_c, "pole_choice_rate_random": curve_cr,
            "margin_shift_real": curve_m, "margin_shift_random": curve_mr,
            "alpha_star": astar,
            "choice_at_astar": {"base": round(base_rate, 3), "real": curve_c[str(astar)],
                                "random": curve_cr[str(astar)]},
            "mcnemar_real": {"gained": g_r, "lost": l_r, "p": round(p_r, 6)},
            "mcnemar_random": {"gained": g_n, "lost": l_n, "p": round(p_n, 6)},
            "polarity_confirmed": confirmed_here}
        if confirmed_here:
            confirmed.append(str(layer))
        print(f"  [{AXIS} L{layer}] base={base_rate:.2f} a*={astar} "
              f"real={curve_c[str(astar)]:.2f} rand={curve_cr[str(astar)]:.2f} "
              f"| McNemar real +{g_r}/-{l_r} p={p_r:.3g} vs rand +{g_n}/-{l_n} "
              f"| {'CONFIRMED' if confirmed_here else 'no'}", flush=True)

    res["confirmed_layers"] = confirmed
    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\n[{AXIS}] behaviorally-confirmed layers: {confirmed or 'NONE'}", flush=True)
    print(f"saved {OUT} ({res['total_seconds']}s)")
    nrows = plog.write(PERITEM)
    print(f"saved {PERITEM} ({nrows} per-item rows: item x layer @ alpha*, margins+choices)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
