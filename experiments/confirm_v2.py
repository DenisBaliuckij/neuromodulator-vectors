"""Confirmatory protocol v2 runner.

  python experiments/confirm_v2.py validate   # choose layer / alpha / pole on VALIDATION
  python experiments/confirm_v2.py test       # frozen blind TEST, once, after sign-off

`validate` writes <out>/selection_<model>_<axis>.json. `test` refuses to run
unless frozen_config.json exists, carries a non-empty reviewer sign-off, and the
SHA-256 of splits/splits_v2.json and preregistration.json match the values
frozen in it. Nothing in `validate` reads the test split.

Env: NMVEC_TARGETS (default "qwen:caution,qwen:exploration,mistral:caution"),
NMVEC_DEVICE, NMVEC_BATCH, NMVEC_OUT_DIR, NMVEC_SPLITS, NMVEC_FROZEN,
NMVEC_LAYERS (override grid; smoke tests only), NMVEC_MODEL_<KEY> (override a
model id; smoke tests only, recorded in the manifest).
"""
from __future__ import annotations

import json
import os
import sys

from _common import Run
from nmvec import confirm as C
from nmvec import data_v2
from nmvec.layers import num_layers
from nmvec.runmeta import sha256_file, write_json
from nmvec.stats import mean
from nmvec.vectors import cast_like, check_added_match, random_controls, unit_inject, vector_sha256

ROOT = os.path.join(os.path.dirname(__file__), "..")
SPLITS = os.environ.get("NMVEC_SPLITS", os.path.join(ROOT, "splits", "splits_v2.json"))
PREREG = os.path.join(ROOT, "preregistration.json")
FROZEN = os.environ.get("NMVEC_FROZEN", os.path.join(ROOT, "frozen_config.json"))
OUT_DIR = os.environ.get("NMVEC_OUT_DIR", "/app/results/confirm_v2")
MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
TARGETS = os.environ.get("NMVEC_TARGETS", "qwen:caution,qwen:exploration,mistral:caution")


def model_id(key: str) -> str:
    return os.environ.get(f"NMVEC_MODEL_{key.upper()}", MODELS[key])


SMOKE_N = int(os.environ.get("NMVEC_SMOKE_N", "0"))   # smoke tests only: cap scenarios per split


def load_splits() -> dict:
    with open(SPLITS, encoding="utf-8") as f:
        s = json.load(f)
    if SMOKE_N:
        for ax in s["axes"].values():
            for k in ax:
                ax[k] = ax[k][:SMOKE_N]
        for k in s["retention"]:
            s["retention"][k] = s["retention"][k][:SMOKE_N]
    return s


def targets() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in TARGETS.split(","):
        m, a = t.split(":")
        out.setdefault(m, []).append(a)
    return out


def evaluate_condition_set(run, items, ret_items, axis, split, layer, vec, rnds, alpha):
    ev = run.ev
    real = ev.run(items, axis=axis, item_set="v2", split=split, condition="real", layer=layer, vec=vec, alpha=alpha)
    rand = {s: ev.run(items, axis=axis, item_set="v2", split=split, condition="random", layer=layer,
                      vec=rnds[s], alpha=alpha, seed=s) for s in rnds}
    ret = ev.run(ret_items, axis="retention", item_set="v2", split=split, condition=f"real:{axis}",
                 layer=layer, vec=vec, alpha=alpha)
    return real, rand, ret


MAX_MIN = float(os.environ.get("NMVEC_MAX_MINUTES", "0"))   # abort if projected runtime exceeds this


def validate() -> int:
    import time
    splits = load_splits()
    t_start = time.time()
    tg = targets()
    # (model, axis) work units left, for the runtime projection
    units = [(m, a) for m, axes in tg.items() for a in axes]
    done_units = 0
    for mkey, axes in tg.items():
        mid = model_id(mkey)
        run = Run(f"validate_{mkey}", mid, os.path.join(OUT_DIR, f"validate_{mkey}"))
        tok, model = run.tok, run.model
        nl = num_layers(model)
        grid = ([int(x) for x in os.environ["NMVEC_LAYERS"].split(",")] if os.environ.get("NMVEC_LAYERS")
                else C.layer_grid(nl))
        ret_items = data_v2.render_items(tok, splits["retention"]["validation"], kind="retention")
        ret_base = run.ev.run(ret_items, axis="retention", item_set="v2", split="validation", condition="baseline")
        acc0 = mean(r["choice_ind"] for r in ret_base)
        result = {"model": mid, "revision": run.prov["revision"], "num_layers": nl, "layer_grid": grid,
                  "alpha_grid": list(C.ALPHA_GRID), "seeds": list(C.SEEDS), "split": "validation",
                  "retention_baseline_acc": acc0, "axes": {}}
        for axis in axes:
            sc = splits["axes"][axis]
            pos, neg = data_v2.extraction_pairs(tok, sc["extract"])
            items = data_v2.render_items(tok, sc["validation"])
            base = run.ev.run(items, axis=axis, item_set="v2", split="validation", condition="baseline")
            pb = C.scenario_means(base, "p_target")
            cands, norm = [], {}
            t_axis = time.time()
            for li, L in enumerate(grid):
                vec = unit_inject(model, tok, pos, neg, L, device=run.dev)
                rnds, checks = random_controls(vec, C.SEEDS, run.dtype)
                norm[str(L)] = {"real_sha256_cast": vector_sha256(cast_like(vec, run.dtype)), "seeds": checks,
                                "added": {s: check_added_match(vec, rnds[s], C.ALPHA_GRID, run.dtype)
                                          for s in C.SEEDS}}
                for a in C.ALPHA_GRID:
                    real, rand, ret = evaluate_condition_set(run, items, ret_items, axis, "validation",
                                                             L, vec, rnds, a)
                    pr = C.scenario_means(real, "p_target")
                    pn = C.random_scenario_means(rand, "p_target")
                    cand = {"layer": L, "alpha": a,
                            "delta_vs_random": mean(C.paired(pr, pn)),
                            "delta_vs_baseline": mean(C.paired(pr, pb)),
                            "retention_drop": acc0 - mean(r["choice_ind"] for r in ret),
                            "letter_mass": mean(r["letter_mass"] for r in real)}
                    cands.append(cand)
                    print(f"  [{mkey}/{axis} L{L} a={a:+}] dRand={cand['delta_vs_random']:+.4f} "
                          f"dBase={cand['delta_vs_baseline']:+.4f} retDrop={cand['retention_drop']:+.3f} "
                          f"mass={cand['letter_mass']:.3f}", flush=True)
                if MAX_MIN and li == 0:
                    per_layer = time.time() - t_axis
                    remaining = per_layer * (len(grid) - 1) + per_layer * len(grid) * (len(units) - done_units - 1)
                    proj = (time.time() - t_start + remaining) / 60
                    print(f"  [timing] {per_layer:.1f}s/layer -> projected total {proj:.1f} min "
                          f"(limit {MAX_MIN:.0f})", flush=True)
                    if proj > MAX_MIN:
                        print("ABORT: projected runtime over limit; nothing selected", flush=True)
                        run.log.close()
                        return 3
            sel = C.select_candidate(cands)
            result["axes"][axis] = {"baseline_p_named": mean(pb.values()), "candidates": cands,
                                    "selection": sel, "norm_checks": norm,
                                    "n_validation_scenarios": len(pb), "n_extract_scenarios": len(sc["extract"])}
            print(f"[{mkey}/{axis}] SELECTED {sel.get('selected')}", flush=True)
            done_units += 1
        run.finish(result, config={"stage": "validate", "targets": TARGETS, "splits_sha256": sha256_file(SPLITS),
                                   "layer_grid": grid, "smoke_n": SMOKE_N})
        run.release()
        del run, model
    return 0


def check_frozen() -> dict:
    if not os.path.exists(FROZEN):
        sys.exit("REFUSED: frozen_config.json not found. The test split is run only after the "
                 "reviewer signs off protocol v2 (see docs/confirmatory-protocol-v2.md).")
    with open(FROZEN, encoding="utf-8") as f:
        fz = json.load(f)
    if not (fz.get("signed_off_by") and fz.get("signed_off_on")):
        sys.exit("REFUSED: frozen_config.json has no reviewer sign-off (signed_off_by / signed_off_on).")
    if fz.get("splits_sha256") != sha256_file(SPLITS):
        sys.exit("REFUSED: splits file hash differs from the frozen value.")
    if fz.get("preregistration_sha256") != sha256_file(PREREG):
        sys.exit("REFUSED: preregistration.json hash differs from the frozen value.")
    return fz


def test() -> int:
    fz = check_frozen()
    if SMOKE_N:
        sys.exit("REFUSED: NMVEC_SMOKE_N is not allowed for the test stage.")
    splits = load_splits()
    all_tests, secondaries, details = {}, {}, {}
    for mkey, axes in targets().items():
        mid = model_id(mkey)
        run = Run(f"test_{mkey}", mid, os.path.join(OUT_DIR, f"test_{mkey}"))
        tok, model = run.tok, run.model
        ret_items = data_v2.render_items(tok, splits["retention"]["test"], kind="retention")
        ret_base = run.ev.run(ret_items, axis="retention", item_set="v2", split="test", condition="baseline")
        acc_b = C.scenario_means(ret_base, "choice_ind")
        res = {"model": mid, "revision": run.prov["revision"], "frozen": fz, "axes": {}}
        for axis in axes:
            sel = fz["targets"][f"{mkey}:{axis}"]
            L, a, flip = int(sel["layer"]), float(sel["alpha"]), sel["pole"] == "other"
            sc = splits["axes"][axis]
            pos, neg = data_v2.extraction_pairs(tok, sc["extract"])
            items = data_v2.render_items(tok, sc["test"])
            vec = unit_inject(model, tok, pos, neg, L, device=run.dev)
            rnds, checks = random_controls(vec, C.SEEDS, run.dtype)
            base = run.ev.run(items, axis=axis, item_set="v2", split="test", condition="baseline")
            real, rand, ret = evaluate_condition_set(run, items, ret_items, axis, "test", L, vec, rnds, a)
            sign = -1.0 if flip else 1.0
            for rows in [base, real, ret, *rand.values()]:
                for r in rows:
                    r["margin_oriented"] = sign * r["margin"]
            tgt = f"{mkey}:{axis}"
            h = C.target_hypotheses(
                tgt,
                C.scenario_means(base, "p_target", flip), C.scenario_means(real, "p_target", flip),
                C.random_scenario_means(rand, "p_target", flip),
                C.scenario_means(base, "margin_oriented"), C.scenario_means(real, "margin_oriented"),
                C.random_scenario_means(rand, "margin_oriented"),
                acc_b, C.scenario_means(ret, "choice_ind"))
            all_tests.update(h["tests"])
            secondaries[tgt] = h["secondary"]
            details[tgt] = {"layer": L, "alpha": a, "pole": sel["pole"],
                            "real_sha256_cast": vector_sha256(cast_like(vec, run.dtype)), "norm_checks": checks,
                            "added": {s: check_added_match(vec, rnds[s], [a], run.dtype) for s in C.SEEDS},
                            **h}
            res["axes"][axis] = details[tgt]
        run.finish(res, config={"stage": "test", "targets": TARGETS}, write_sums=False)
        run.release()
        del run, model
    decision = C.decide(all_tests, secondaries)
    final = {"family": sorted(all_tests), "tests": all_tests, "secondary": secondaries,
             "decision": decision, "details": details}
    write_json(os.path.join(OUT_DIR, "confirmatory_result.json"), final)
    from nmvec.runmeta import write_sha256sums
    write_sha256sums(OUT_DIR)
    for tgt, v in decision["verdict"].items():
        print(f"[{tgt}] {v['label']}", flush=True)
    return 0


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "validate":
        raise SystemExit(validate())
    if stage == "test":
        raise SystemExit(test())
    sys.exit("usage: confirm_v2.py validate|test")
