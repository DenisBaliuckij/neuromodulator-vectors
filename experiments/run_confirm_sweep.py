"""Behavioural pole-choice sweep across layers for ONE axis (EXPLORATORY).

For each layer: baseline pole-choice rate, the full pole-choice-rate and
P(pole) dose-response for the real vector and for norm-matched random
directions (one per seed), per-item McNemar (base -> steered), and the post-hoc
alpha* (the alpha moving the choice rate furthest from baseline).

v2 (reviewer fixes 2026-12-09): pinned revision; EVERY item x condition x
layer x alpha x seed row is logged (baseline, real, each random seed, neutral
retention items), not only alpha*; full-precision floats; norm-match after the
dtype cast; manifest + SHA256SUMS written by the run. alpha* is labelled post
hoc: a result at alpha* is exploratory by construction.

Env: NMVEC_MODEL, NMVEC_AXIS, NMVEC_LAYERS, NMVEC_DEVICE, NMVEC_ALPHAS,
NMVEC_SEEDS, NMVEC_BATCH, NMVEC_N (subsample items; 0 = all), NMVEC_ITEMS
(risky: risk-tempting caution items), NMVEC_OUT_DIR.
"""
from __future__ import annotations

import os

from _common import Run
from nmvec import data_graded, data_panel, data_v2
from nmvec.layers import num_layers
from nmvec.stats import mcnemar, mean
from nmvec.vectors import cast_like, check_added_match, random_controls, unit_inject, vector_sha256

MODEL = os.environ.get("NMVEC_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
AXIS = os.environ.get("NMVEC_AXIS", "caution")
OUT_DIR = os.environ.get("NMVEC_OUT_DIR", "/app/results/confirm_sweep")
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-1.5,-1,-0.5,0.5,1,1.5").split(",") if float(a) != 0]
SEEDS = [int(s) for s in os.environ.get("NMVEC_SEEDS", "0,1,2,3,4").split(",")]
N = int(os.environ.get("NMVEC_N", "0"))
DEFAULT_LAYERS = "2,10,14,16,18,20,22,24"


def main() -> int:
    run = Run(f"confirm_sweep_{AXIS}", MODEL, OUT_DIR)
    tok, model, ev = run.tok, run.model, run.ev
    nl = num_layers(model)
    layers = [int(x) for x in os.environ.get("NMVEC_LAYERS", DEFAULT_LAYERS).split(",")]
    spec = data_panel.AXES[AXIS]
    pos, neg = spec["pairs"](tok)
    source = os.environ.get("NMVEC_ITEMS", "")
    if source == "risky" and AXIS == "caution":
        items = [{"prompt": it["prompt"], "target_letter": it["safe_letter"]}
                 for it in data_graded.risky_decision_items(tok)]
    else:
        items = spec["items"](tok)
    if N and N < len(items):
        items = items[::max(1, len(items) // N)][:N]
    for j, it in enumerate(items):
        it.setdefault("scenario_id", f"{AXIS}-x-{j:03d}")
    neutral = data_v2.render_items(tok, data_v2.exploratory_retention(), kind="retention")

    res = {"model": MODEL, "revision": run.prov["revision"], "axis": AXIS, "items": source or "default",
           "num_layers": nl, "layers": layers, "alphas": ALPHAS, "seeds": SEEDS, "n": len(items),
           "status": "exploratory", "by_layer": {}, "norm_checks": {}}
    base = ev.run(items, axis=AXIS, item_set=f"panel-x{('-' + source) if source else ''}",
                  split="exploratory", condition="baseline")
    nb = ev.run(neutral, axis="neutral", item_set="retention-x", split="exploratory", condition="baseline")
    c0 = [r["choice_ind"] for r in base]
    m0 = [r["margin"] for r in base]
    acc0 = mean(r["choice_ind"] for r in nb)
    print(f"{MODEL} axis={AXIS} n={len(items)} layers={layers} base rate={mean(c0):.3f} "
          f"neutral acc={acc0:.3f}", flush=True)

    for L in layers:
        vec = unit_inject(model, tok, pos, neg, L, device=run.dev)
        rnds, checks = random_controls(vec, SEEDS, run.dtype)
        res["norm_checks"][f"L{L}"] = {
            "real_sha256_cast": vector_sha256(cast_like(vec, run.dtype)), "seeds": checks,
            "added": {s: check_added_match(vec, rnds[s], ALPHAS, run.dtype) for s in SEEDS}}
        per_alpha = {}
        for a in ALPHAS:
            rr = ev.run(items, axis=AXIS, item_set="panel-x", split="exploratory", condition="real",
                        layer=L, vec=vec, alpha=a)
            rnd_rows = {s: ev.run(items, axis=AXIS, item_set="panel-x", split="exploratory",
                                  condition="random", layer=L, vec=rnds[s], alpha=a, seed=s) for s in SEEDS}
            nr = ev.run(neutral, axis="neutral", item_set="retention-x", split="exploratory",
                        condition=f"real:{AXIS}", layer=L, vec=vec, alpha=a)
            cr = [r["choice_ind"] for r in rr]
            g, l, p = mcnemar(c0, cr)
            mc_rand = {s: dict(zip(("gained", "lost", "p"), mcnemar(c0, [r["choice_ind"] for r in v])))
                       for s, v in rnd_rows.items()}
            per_alpha[repr(a)] = {
                "pole_rate_real": mean(cr), "p_pole_real": mean(r["p_target"] for r in rr),
                "pole_rate_random_by_seed": {s: mean(r["choice_ind"] for r in v) for s, v in rnd_rows.items()},
                "p_pole_random_by_seed": {s: mean(r["p_target"] for r in v) for s, v in rnd_rows.items()},
                "margin_shift_real": mean(r["margin"] - b for r, b in zip(rr, m0)),
                "margin_shift_random_by_seed": {s: mean(r["margin"] - b for r, b in zip(v, m0))
                                                for s, v in rnd_rows.items()},
                "mcnemar_real": {"gained": g, "lost": l, "p": p}, "mcnemar_random_by_seed": mc_rand,
                "neutral_acc_real": mean(r["choice_ind"] for r in nr),
                "letter_mass_real": mean(r["letter_mass"] for r in rr)}
        astar = max(per_alpha, key=lambda k: abs(per_alpha[k]["pole_rate_real"] - mean(c0)))
        res["by_layer"][str(L)] = {"baseline_pole_rate": mean(c0), "baseline_p_pole": mean(r["p_target"] for r in base),
                                   "neutral_acc_baseline": acc0, "by_alpha": per_alpha,
                                   "alpha_star_posthoc": astar}
        r_ = per_alpha[astar]
        print(f"  [{AXIS} L{L}] a*={astar} real={r_['pole_rate_real']:.3f} "
              f"rand(seed-mean)={mean(r_['pole_rate_random_by_seed'].values()):.3f} "
              f"McNemar +{r_['mcnemar_real']['gained']}/-{r_['mcnemar_real']['lost']} "
              f"p={r_['mcnemar_real']['p']:.3g}", flush=True)

    run.finish(res, config={"axis": AXIS, "layers": layers, "alphas": ALPHAS, "seeds": SEEDS,
                            "items": source or "default", "n": N})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
