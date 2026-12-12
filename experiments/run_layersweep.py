"""Layer sweep (EXPLORATORY): margin control of each panel axis per layer.

For every axis in data_panel.AXES, extract the CAA vector at each layer and
compare the target-pole margin shift of the real vector with norm-matched
random directions, at every alpha.

v2 (reviewer fixes 2026-12-09): pinned model/tokenizer revision; every
item x condition x layer x alpha x seed row is logged (baseline, real, each
random seed, and neutral retention items), not only alpha*; full-precision
floats; norm-match checked after the dtype cast; manifest + SHA256SUMS written
by the run. alpha* is still reported for continuity with the 2026-11 analysis,
but it is labelled post hoc and every alpha is in the rows file.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYERS, NMVEC_ALPHAS, NMVEC_SEEDS,
NMVEC_BATCH, NMVEC_CAUTION_N, NMVEC_OUT_DIR.
"""
from __future__ import annotations

import os

from _common import Run
from nmvec import data_panel, data_v2
from nmvec.layers import num_layers
from nmvec.stats import mean, sign_test
from nmvec.vectors import cast_like, check_added_match, random_controls, unit_inject, vector_sha256

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
OUT_DIR = os.environ.get("NMVEC_OUT_DIR", "/app/results/layersweep")
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-1,1").split(",")]
SEEDS = [int(s) for s in os.environ.get("NMVEC_SEEDS", "0,1,2,3,4").split(",")]
CAUTION_N = int(os.environ.get("NMVEC_CAUTION_N", "48"))


def main() -> int:
    run = Run("layersweep", MODEL, OUT_DIR)
    tok, model, ev = run.tok, run.model, run.ev
    nl = num_layers(model)
    default_layers = ",".join(str(int(round(nl * f))) for f in (0.2, 0.35, 0.5, 0.65, 0.8, 0.9))
    layers = [int(x) for x in os.environ.get("NMVEC_LAYERS", default_layers).split(",")]
    neutral = data_v2.render_items(tok, data_v2.exploratory_retention(), kind="retention")
    res = {"model": MODEL, "revision": run.prov["revision"], "num_layers": nl, "layers": layers,
           "alphas": ALPHAS, "seeds": SEEDS, "status": "exploratory", "axes": {}, "norm_checks": {}}
    ev.run(neutral, axis="neutral", item_set="retention-x", split="exploratory", condition="baseline")

    for name, spec in data_panel.AXES.items():
        items = spec["items"](tok)
        if name == "caution":
            items = items[:CAUTION_N]
        for j, it in enumerate(items):
            it.setdefault("scenario_id", f"{name}-x-{j:03d}")
        pos, neg = spec["pairs"](tok)
        base = ev.run(items, axis=name, item_set="panel-x", split="exploratory", condition="baseline")
        m0 = [r["margin"] for r in base]
        res["axes"][name] = {"neuromodulator": spec["neuromodulator"], "n": len(items), "by_layer": {}}
        for L in layers:
            vec = unit_inject(model, tok, pos, neg, L, device=run.dev)
            rnds, checks = random_controls(vec, SEEDS, run.dtype)
            res["norm_checks"][f"{name}/L{L}"] = {
                "real_sha256_cast": vector_sha256(cast_like(vec, run.dtype)), "seeds": checks,
                "added": {s: check_added_match(vec, rnds[s], ALPHAS, run.dtype) for s in SEEDS}}
            per_alpha = {}
            for a in ALPHAS:
                rr = ev.run(items, axis=name, item_set="panel-x", split="exploratory", condition="real",
                            layer=L, vec=vec, alpha=a)
                dr = [r["margin"] - b for r, b in zip(rr, m0)]
                rand_by_seed = {}
                for s in SEEDS:
                    rn = ev.run(items, axis=name, item_set="panel-x", split="exploratory",
                                condition="random", layer=L, vec=rnds[s], alpha=a, seed=s)
                    rand_by_seed[s] = [r["margin"] - b for r, b in zip(rn, m0)]
                ev.run(neutral, axis="neutral", item_set="retention-x", split="exploratory",
                       condition=f"real:{name}", layer=L, vec=vec, alpha=a)
                dn = [mean([rand_by_seed[s][j] for s in SEEDS]) for j in range(len(items))]
                direction = 1.0 if mean(dr) >= 0 else -1.0
                wins, trials, p = sign_test([direction * (dr[j] - dn[j]) for j in range(len(items))])
                per_alpha[repr(a)] = {"mean_real": mean(dr), "mean_random_seedavg": mean(dn),
                                      "mean_random_by_seed": {s: mean(v) for s, v in rand_by_seed.items()},
                                      "wins": wins, "trials": trials, "p": p,
                                      "genuine_control": p < 0.05 and abs(mean(dr)) > 1.3 * abs(mean(dn))}
            astar = max(per_alpha, key=lambda k: abs(per_alpha[k]["mean_real"]))
            res["axes"][name]["by_layer"][str(L)] = {"m0": mean(m0), "by_alpha": per_alpha,
                                                     "alpha_star_posthoc": astar}
            rec = per_alpha[astar]
            print(f"  [{name} L{L}] a*={astar} real={rec['mean_real']:.3f} rand={rec['mean_random_seedavg']:.3f} "
                  f"{rec['wins']}/{rec['trials']} p={rec['p']:.3g}", flush=True)

    run.finish(res, config={"layers": layers, "alphas": ALPHAS, "seeds": SEEDS, "caution_n": CAUTION_N})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
