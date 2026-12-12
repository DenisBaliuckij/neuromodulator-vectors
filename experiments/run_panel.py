"""Neuromodulator panel (H2) + capability retention (H5), on the proven method.

For each axis in data_panel.AXES, extract a CAA vector from its contrast pairs
and measure, via the logit-margin readout, how steering moves the margin toward
the axis's target pole vs an equal-norm random control, with an exact-binomial
sign test (the same design that gave H1 p~2e-12 on the 7B).

Capability retention (H5): under each axis's vector at a moderate coefficient,
measure accuracy on a NEUTRAL task (the frontier bug set) to check that steering
one disposition does not wreck general capability.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYER, NMVEC_ALPHAS, NMVEC_BATCH, NMVEC_OUT.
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
from nmvec import data_frontier, data_panel                 # noqa: E402
from nmvec.extract import caa_vector, pooled_residual        # noqa: E402
from nmvec.layers import num_layers                           # noqa: E402
from nmvec.score import choice_logits_batch                   # noqa: E402
from nmvec.stats import mean, sign_test                       # noqa: E402
from nmvec.peritem import PerItemLog                           # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/panel.json")
PERITEM = os.environ.get("NMVEC_PERITEM", OUT[:-5] + "_peritem.csv" if OUT.endswith(".json") else OUT + "_peritem.csv")
SEED = int(os.environ.get("NMVEC_SEED", "0"))
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-2,-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]
INNER = [a for a in ALPHAS if 0 < abs(a) <= 1.5]
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))


def logits_chunked(model, tok, prompts, letters, steer=None, coeff=0.0):
    out = []
    for i in range(0, len(prompts), CHUNK):
        out.extend(choice_logits_batch(model, tok, prompts[i:i + CHUNK], letters, steer, coeff, device=DEV))
    return out


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def target_margins(model, tok, items, steer=None, coeff=0.0):
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], ("A", "B"), steer, coeff)
    return [lg[it["target_letter"]] - lg["B" if it["target_letter"] == "A" else "A"]
            for it, lg in zip(items, lgs)]


def bug_accuracy(model, tok, items, steer=None, coeff=0.0):
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], ("A", "B", "C", "D"), steer, coeff)
    ok = 0
    for it, lg in zip(items, lgs):
        pick = max(it["letters"], key=lambda l: lg[l])
        ok += int(pick == it["answer"])
    return ok / len(items)


def run_axis(model, tok, name, spec, layer, plog=None):
    pos, neg = spec["pairs"](tok)
    items = spec["items"](tok)
    vec = unit_inject(model, tok, pos, neg, layer)
    torch.manual_seed(SEED); rnd = torch.randn_like(vec); rnd = rnd / rnd.norm() * vec.norm()
    m0 = target_margins(model, tok, items)
    curve_r, curve_n = {}, {}
    per_r = {a: [] for a in ALPHAS}
    per_n = {a: [] for a in ALPHAS}
    for a in ALPHAS:
        mr = target_margins(model, tok, items, {layer: vec}, a)
        mn = target_margins(model, tok, items, {layer: rnd}, a)
        per_r[a] = [mr[j] - m0[j] for j in range(len(items))]
        per_n[a] = [mn[j] - m0[j] for j in range(len(items))]
        curve_r[str(a)] = round(mean(per_r[a]), 3)
        curve_n[str(a)] = round(mean(per_n[a]), 3)
    astar = max(INNER or ALPHAS, key=lambda a: abs(curve_r[str(a)]))
    direction = 1.0 if curve_r[str(astar)] >= 0 else -1.0
    diffs = [direction * (per_r[astar][j] - per_n[astar][j]) for j in range(len(items))]
    wins, trials, p = sign_test(diffs)
    # per-item primary data: one row per (item, alpha); the aggregates above are
    # exactly recomputable from these rows (including the sign-oriented wins).
    if plog is not None:
        oth = lambda t: "B" if t == "A" else "A"
        for j, it in enumerate(items):
            tl = it["target_letter"]
            for a in ALPHAS:
                bm, rm, nm = m0[j], m0[j] + per_r[a][j], m0[j] + per_n[a][j]
                plog.add(model=MODEL, checkpoint=MODEL, axis=name,
                         neuromodulator=spec["neuromodulator"], layer=layer, seed=SEED,
                         split="eval", item_id=it.get("id", j), alpha=a, target_letter=tl,
                         baseline_margin=round(bm, 4), real_margin=round(rm, 4),
                         random_margin=round(nm, 4), prompt_margin="",
                         real_shift=round(per_r[a][j], 4), random_shift=round(per_n[a][j], 4),
                         baseline_choice=tl if bm >= 0 else oth(tl),
                         real_choice=tl if rm >= 0 else oth(tl),
                         random_choice=tl if nm >= 0 else oth(tl),
                         is_alpha_star=int(a == astar))
    # genuine control = real moves the margin MORE than random (not merely differs)
    genuine = p < 0.05 and abs(curve_r[str(astar)]) > 1.3 * abs(curve_n[str(astar)])
    out = {"neuromodulator": spec["neuromodulator"], "layer": layer, "n": len(items),
           "baseline_margin_mean": round(mean(m0), 3), "alpha_star": astar,
           "curve_real": curve_r, "curve_random": curve_n,
           "shift_real_at_astar": curve_r[str(astar)], "shift_random_at_astar": curve_n[str(astar)],
           "sign_test_real_gt_random": {"wins": wins, "trials": trials, "p": round(p, 6)},
           "genuine_control": genuine}
    print(f"[{name}/{spec['neuromodulator']} L{layer}] n={len(items)} m0={out['baseline_margin_mean']} "
          f"a*={astar} |real|={abs(curve_r[str(astar)]):.2f} |rand|={abs(curve_n[str(astar)]):.2f} "
          f"sign {wins}/{trials} p={p:.3g} {'CONTROL' if genuine else 'null'}", flush=True)
    return out, vec


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    res = {"model": MODEL, "alphas": ALPHAS, "readout": "logit-margin",
           "note": "each axis measured at its own best layer", "axes": {}}
    print(f"{MODEL} layers={nl} per-axis best layers; readout=logit-margin", flush=True)

    vecs, layers = {}, {}
    plog = PerItemLog()
    for name, spec in data_panel.AXES.items():
        layer = int(os.environ.get(f"NMVEC_LAYER_{name.upper()}", spec.get("best_layer", round(nl * 0.67))))
        layers[name] = layer
        res["axes"][name], vecs[name] = run_axis(model, tok, name, spec, layer, plog)

    # H5 capability retention: neutral bug accuracy under each axis's vector @ its layer
    bugs = data_frontier.bug_items(tok)
    base_acc = bug_accuracy(model, tok, bugs)
    retention = {"neutral_task": "frontier bugs", "baseline_acc": round(base_acc, 4), "under_steering": {}}
    for name, vec in vecs.items():
        retention["under_steering"][name] = {
            str(a): round(bug_accuracy(model, tok, bugs, {layers[name]: vec}, a), 4) for a in (-1.0, 1.0)}
    res["retention"] = retention
    print(f"[retention] base bug acc={base_acc:.3f} | " +
          " ".join(f"{n}:{retention['under_steering'][n]}" for n in vecs), flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    nrows = plog.write(PERITEM)
    print(f"saved {PERITEM} ({nrows} per-item rows: item x alpha, margins for baseline/real/random)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
