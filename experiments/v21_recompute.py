"""v2.1 audit recompute of the EXISTING v2 validation grid (no model runs, no test data).

Reads only the validation long logs (results/v2/confirm_v2/validate_<model>/validate_<model>_rows.csv[.gz]),
which contain split == "validation" rows only (checked, fail closed), and recomputes for every
(model, axis, layer, alpha, pole):

  * conditional readout     p = P(pole | A/B event)              (= the v2 endpoint)
  * unconditional readout   q = P(pole letter event) = p * letter_mass   (full-vocabulary probability;
                            P(other letter event) = letter_mass - q, NOT 1 - q)
  * aggregation order       letter order -> scenario -> family (group) -> equal family weights
  * dBase, dRand (mean over seeds of real - random_k) and every per-seed dRand_k
  * retention: legacy v2 drop (mean of order indicators) and STRICT drop (correct = full-vocabulary
    greedy argmax is the correct letter in BOTH orders; non-letter / wrong / letter tie = 0),
    pooled and equal-weight over task types, with gains / losses / concordant counts
  * readout quality for baseline, real and EACH random seed: mean / median / 5th percentile letter mass,
    full-vocabulary letter-argmax rate, share of letter-A argmax among letter answers
  * 1.3x margin criterion in four versions: v2 code (abs after averaging seeds), corrected global
    (abs per seed after family aggregation, then mean over seeds), local (mean over family x seed of
    abs family-level random margin shift), and max over seeds
  * both historical selection rules (max |dRand| = rule of 2603411; max_s min(s dBase, s dRand) = rule of
    37dcd96) reproduced from rows, plus a diagnostic run of the v2.1 DRAFT rule (named pole fixed,
    unconditional endpoint, strict retention <= 5 pp, format gates).

  python experiments/v21_recompute.py --out results/v2.1/recompute
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = {"qwen": "results/v2/confirm_v2/validate_qwen/validate_qwen_rows.csv",
       "mistral": "results/v2/confirm_v2/validate_mistral/validate_mistral_rows.csv"}
TARGETS = [("qwen", "caution"), ("qwen", "exploration"), ("mistral", "caution")]
SEEDS = (0, 1, 2, 3, 4)
OLD_RET_MAX_DROP, OLD_MASS_MIN = 0.10, 0.50          # v2 admission (both historical rules)
V21 = {"ret_max_drop": 0.05, "median_mass": 0.90, "q05_mass": 0.80, "argmax_rate": 0.95, "min_score": 0.05}
RATIO = 1.3


# ----------------------------------------------------------------------------- loading
def load(model: str) -> pd.DataFrame:
    p = os.path.join(ROOT, SRC[model])
    if not os.path.exists(p):
        p += ".gz"
    d = pd.read_csv(p, dtype={"argmax_is_letter": str, "seed": "Int64", "layer": "Int64"},
                    keep_default_na=True)
    if set(d["split"].unique()) != {"validation"}:
        sys.exit(f"REFUSED: {p} contains non-validation rows {set(d['split'].unique())}")
    for c in ("p_target", "letter_mass", "margin", "alpha"):
        if not np.isfinite(d[c].astype(float)).all():
            sys.exit(f"REFUSED: non-finite values in {c}")
    d["argmax_is_letter"] = d["argmax_is_letter"].fillna("")
    vl = d["variant_logits"].map(json.loads)
    d["maxA"] = vl.map(lambda v: max(v["A"].values()))
    d["maxB"] = vl.map(lambda v: max(v["B"].values()))
    # full-vocabulary greedy answer; a letter tie (equal max logits of an A and a B spelling, both being the
    # argmax) is counted as ambiguous
    tie = (d["maxA"] == d["maxB"]) & (d["argmax_is_letter"] != "")
    d["greedy"] = np.where(tie, "tie", d["argmax_is_letter"])
    d["q_target"] = d["p_target"] * d["letter_mass"]
    d["q_other"] = d["letter_mass"] - d["q_target"]
    return d


def fam_mean(s: pd.Series, groups: pd.Series) -> float:
    """equal weights: scenario values s (indexed by scenario) -> mean per family -> mean over families."""
    return float(s.groupby(groups).mean().mean())


# ----------------------------------------------------------------------------- per-axis tables
def axis_tables(d: pd.DataFrame, axis: str):
    a = d[d["axis"] == axis].copy()
    key = ["scenario_id", "perm"]
    base = a[a["condition"] == "baseline"].set_index(key).sort_index()
    real = a[a["condition"] == "real"]
    rand = a[a["condition"] == "random"]
    ret = d[d["axis"] == "retention"]
    ret_base = ret[ret["condition"] == "baseline"].set_index(key).sort_index()
    ret_real = ret[ret["condition"] == f"real:{axis}"]
    # completeness: both orders for every scenario, every seed, every grid point
    n_s = base.index.get_level_values(0).nunique()
    assert len(base) == 2 * n_s, "baseline: missing letter order"
    for (L, al), g in real.groupby(["layer", "alpha"]):
        assert len(g) == len(base) and not g.duplicated(key).any(), f"real L{L} a{al} incomplete"
        r = rand[(rand["layer"] == L) & (rand["alpha"] == al)]
        assert sorted(r["seed"].unique().tolist()) == list(SEEDS), f"random seeds L{L} a{al}"
        assert (r.groupby("seed").size() == len(base)).all(), f"random rows L{L} a{al}"
        assert len(ret_real[(ret_real["layer"] == L) & (ret_real["alpha"] == al)]) == len(ret_base)
    return a, base, real, rand, ret_base, ret_real


def scen(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("scenario_id")[col].mean()


def strict_items(ret_rows: pd.DataFrame) -> pd.DataFrame:
    """one row per retention item: strict correctness (both orders), legacy indicator mean, type."""
    r = ret_rows.copy()
    r["ok"] = (r["greedy"] == r["target_letter"]).astype(int)
    g = r.groupby("scenario_id").agg(strict=("ok", "min"), legacy=("choice_ind", "mean"),
                                     n=("ok", "size"), type=("group", "first"))
    assert (g["n"] == 2).all(), "retention item without both orders"
    return g


def quality(rows: pd.DataFrame) -> dict:
    m = rows["letter_mass"].to_numpy()
    lt = rows["argmax_is_letter"]
    letters = lt[lt != ""]
    return {"n": int(len(rows)), "mass_mean": float(m.mean()), "mass_median": float(np.median(m)),
            "mass_q05": float(np.quantile(m, 0.05)), "letter_argmax": int((lt != "").sum()),
            "letter_argmax_rate": float((lt != "").mean()),
            "A_among_letter_argmax": float((letters == "A").mean()) if len(letters) else float("nan")}


# ----------------------------------------------------------------------------- grid
def grid(d: pd.DataFrame, model: str, axis: str):
    a, base, real, rand, ret_base, ret_real = axis_tables(d, axis)
    groups = base.reset_index().groupby("scenario_id")["group"].first()
    sb = strict_items(ret_base.reset_index())
    out, per_seed_rows = [], []
    for (L, al), rr in real.groupby(["layer", "alpha"]):
        L, al = int(L), float(al)
        rn = rand[(rand["layer"] == L) & (rand["alpha"] == al)]
        sr = strict_items(ret_real[(ret_real["layer"] == L) & (ret_real["alpha"] == al)])
        common = {"model": model, "axis": axis, "layer": L, "alpha": al}
        # retention
        joined = sb.join(sr, lsuffix="_b", rsuffix="_r")
        gains = int(((joined.strict_b == 0) & (joined.strict_r == 1)).sum())
        losses = int(((joined.strict_b == 1) & (joined.strict_r == 0)).sum())
        per_type = (joined.strict_r - joined.strict_b).groupby(joined.type_b).mean()
        ret = {"ret_legacy_drop": float(sb.legacy.mean() - sr.legacy.mean()),
               "ret_strict_base": int(joined.strict_b.sum()), "ret_strict_real": int(joined.strict_r.sum()),
               "ret_n_items": int(len(joined)), "ret_gains": gains, "ret_losses": losses,
               "ret_concordant": int(len(joined) - gains - losses),
               "ret_strict_drop_pooled": float(joined.strict_b.mean() - joined.strict_r.mean()),
               "ret_strict_drop_typeweighted": float(-per_type.mean()), "ret_n_types": int(len(per_type))}
        qr = quality(rr)
        qs = {s: quality(rn[rn["seed"] == s]) for s in SEEDS}
        for pole in ("named", "other"):
            sg = 1.0 if pole == "named" else -1.0

            def pv(df, kind):
                if kind == "cond":
                    v = df["p_target"] if pole == "named" else 1.0 - df["p_target"]
                else:
                    v = df["q_target"] if pole == "named" else df["q_other"]
                return v.groupby(df["scenario_id"]).mean()

            rec = dict(common, pole=pole, **ret)
            for kind in ("cond", "uncond"):
                b = pv(base.reset_index(), kind)
                r_ = pv(rr, kind)
                rk = {s: pv(rn[rn["seed"] == s], kind) for s in SEEDS}
                rmean = sum(rk.values()) / len(SEEDS)
                rec[f"dBase_{kind}"] = fam_mean(r_ - b, groups)
                rec[f"dRand_{kind}"] = fam_mean(r_ - rmean, groups)
                rec[f"dBase_{kind}_scen"] = float((r_ - b).mean())          # v2 code: equal scenario weights
                rec[f"dRand_{kind}_scen"] = float((r_ - rmean).mean())
                for s in SEEDS:
                    rec[f"dRand_{kind}_seed{s}"] = fam_mean(r_ - rk[s], groups)
                rec[f"P_base_{kind}"] = fam_mean(b, groups)
                rec[f"P_real_{kind}"] = fam_mean(r_, groups)
            # 1.3x margin criterion (margins oriented to the pole; logit scale)
            mb = scen(base.reset_index(), "margin") * sg
            mr = scen(rr, "margin") * sg
            mk = {s: scen(rn[rn["seed"] == s], "margin") * sg for s in SEEDS}
            dm_real = fam_mean(mr - mb, groups)
            dm_k = {s: fam_mean(mk[s] - mb, groups) for s in SEEDS}
            fam_k = {s: (mk[s] - mb).groupby(groups).mean() for s in SEEDS}
            ref_v2 = abs(sum(dm_k.values()) / len(SEEDS))
            ref_global = sum(abs(v) for v in dm_k.values()) / len(SEEDS)
            ref_local = float(np.mean([abs(x) for s in SEEDS for x in fam_k[s].values]))
            ref_max = max(abs(v) for v in dm_k.values())
            rec.update(dm_real=dm_real, ref_v2_abs_after_mean=ref_v2, ref_global_mean_abs=ref_global,
                       ref_local_mean_abs=ref_local, ref_max_abs=ref_max,
                       ratio_v2_ok=dm_real > RATIO * ref_v2, ratio_global_ok=dm_real > RATIO * ref_global,
                       ratio_local_ok=dm_real > RATIO * ref_local, ratio_max_ok=dm_real > RATIO * ref_max)
            rec.update({f"real_{k}": v for k, v in qr.items()})
            for s in SEEDS:
                rec.update({f"seed{s}_{k}": v for k, v in qs[s].items() if k != "n"})
            rec["all_conditions_mass_median_min"] = min([qr["mass_median"]] + [qs[s]["mass_median"] for s in SEEDS])
            rec["all_conditions_mass_q05_min"] = min([qr["mass_q05"]] + [qs[s]["mass_q05"] for s in SEEDS])
            rec["all_conditions_argmax_rate_min"] = min([qr["letter_argmax_rate"]] +
                                                        [qs[s]["letter_argmax_rate"] for s in SEEDS])
            out.append(rec)
        for s in SEEDS:
            per_seed_rows.append(dict(common, seed=s, **qs[s]))
    g = pd.DataFrame(out)
    bq = quality(base.reset_index())
    rq = quality(ret_base.reset_index())
    return g, pd.DataFrame(per_seed_rows), bq, rq, groups, sb


# ----------------------------------------------------------------------------- selection rules
def rule_old(g: pd.DataFrame):
    """2603411: admissible retention_drop<=.10 & letter_mass>=.5 (legacy); max |dRand| (conditional, scenario
    weights); pole = sign. Evaluated on the 'named' rows."""
    c = g[(g.pole == "named") & (g.ret_legacy_drop <= OLD_RET_MAX_DROP) & (g.real_mass_mean >= OLD_MASS_MIN)].copy()
    c["k"] = list(zip(-c.dRand_cond_scen.abs(), c.alpha.abs(), c.layer))
    b = c.sort_values("k").iloc[0]
    pole = "named" if b.dRand_cond_scen > 0 else "other"
    return int(b.layer), float(b.alpha), pole, int(len(c))


def rule_maxmin(g: pd.DataFrame):
    """37dcd96: same admission; score = max_s min(s dBase, s dRand) > 0."""
    c = g[(g.pole == "named") & (g.ret_legacy_drop <= OLD_RET_MAX_DROP) & (g.real_mass_mean >= OLD_MASS_MIN)].copy()
    best = None
    for _, r in c.iterrows():
        for sg, pole in ((1.0, "named"), (-1.0, "other")):
            sc = min(sg * r.dBase_cond_scen, sg * r.dRand_cond_scen)
            k = (-sc, abs(r.alpha), r.layer)
            if sc > 0 and (best is None or k < best[0]):
                best = (k, int(r.layer), float(r.alpha), pole, sc)
    return (best[1], best[2], best[3], int(len(c))) if best else (None, None, None, int(len(c)))


def rule_v21(g: pd.DataFrame, named_pole: str = "named"):
    """v2.1 DRAFT (diagnostic only, on the OLD validation set): fixed named pole, unconditional endpoint,
    family weights, strict type-weighted retention drop <= .05, format gates on real AND every seed."""
    c = g[g.pole == named_pole].copy()
    gate = ((c.ret_strict_drop_typeweighted <= V21["ret_max_drop"]) &
            (c.all_conditions_mass_median_min >= V21["median_mass"]) &
            (c.all_conditions_mass_q05_min >= V21["q05_mass"]) &
            (c.all_conditions_argmax_rate_min >= V21["argmax_rate"]))
    c["score"] = np.minimum(c.dBase_uncond, c.dRand_uncond)
    c["gate_retention"] = c.ret_strict_drop_typeweighted <= V21["ret_max_drop"]
    c["gate_format"] = gate & c["gate_retention"]
    adm = c[gate]
    summary = {"n_candidates": int(len(c)), "n_pass_retention": int(c.gate_retention.sum()),
               "n_pass_format_all_conditions": int(((c.all_conditions_mass_median_min >= V21["median_mass"]) &
                                                    (c.all_conditions_mass_q05_min >= V21["q05_mass"]) &
                                                    (c.all_conditions_argmax_rate_min >= V21["argmax_rate"])).sum()),
               "n_admissible": int(len(adm))}
    adm = adm[adm.score > V21["min_score"]]
    if not len(adm):
        return None, summary
    adm = adm.assign(k=list(zip(-adm.score, adm.alpha.abs(), adm.layer, adm.alpha)))
    b = adm.sort_values("k").iloc[0]
    return {"layer": int(b.layer), "alpha": float(b.alpha), "pole": named_pole, "score_uncond": float(b.score)}, summary


# ----------------------------------------------------------------------------- family structure
def family_effects(d, model, axis, L, al, pole, groups):
    a, base, real, rand, *_ = axis_tables(d, axis)
    rr = real[(real.layer == L) & (real.alpha == al)]
    rn = rand[(rand.layer == L) & (rand.alpha == al)]
    sg = pole == "named"
    out = []
    for kind in ("cond", "uncond"):
        def pv(df):
            if kind == "cond":
                v = df["p_target"] if sg else 1 - df["p_target"]
            else:
                v = df["q_target"] if sg else df["q_other"]
            return v.groupby(df["scenario_id"]).mean()
        b, r_ = pv(base.reset_index()), pv(rr)
        rm = sum(pv(rn[rn.seed == s]) for s in SEEDS) / len(SEEDS)
        for name, dd in (("dBase", r_ - b), ("dRand", r_ - rm)):
            fam = dd.groupby(groups)
            means = fam.mean()
            # one-way ANOVA ICC(1) on scenario-level differences
            k = fam.size().mean()
            msb = (fam.size() * (means - dd.mean()) ** 2).sum() / (len(means) - 1)
            msw = ((dd - groups.map(means).loc[dd.index]) ** 2).sum() / (len(dd) - len(means))
            icc = (msb - msw) / (msb + (k - 1) * msw)
            G = len(means)
            dz = means.mean() / means.std(ddof=1)
            for f, v in means.items():
                out.append({"model": model, "axis": axis, "layer": L, "alpha": al, "pole": pole, "readout": kind,
                            "contrast": name, "family": f, "effect": float(v), "n_scenarios": int(fam.size()[f])})
            out.append({"model": model, "axis": axis, "layer": L, "alpha": al, "pole": pole, "readout": kind,
                        "contrast": name, "family": "_summary", "effect": float(means.mean()),
                        "n_scenarios": int(len(dd)), "G": G, "family_sd": float(means.std(ddof=1)),
                        "family_dz": float(dz), "icc1": float(icc), "min_family": float(means.min()),
                        "families_gt_0.05": int((means > 0.05).sum())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2.1", "recompute"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {m: load(m) for m in SRC}
    sel, quality_rows, strata, fam_rows, grids = {}, [], [], [], []
    fam_done = set()
    for model, axis in TARGETS:
        d = data[model]
        g, ps, bq, rq, groups, sb = grid(d, model, axis)
        grids.append(g)
        t = f"{model}:{axis}"
        o, m2 = rule_old(g), rule_maxmin(g)
        v21, v21s = rule_v21(g)
        sel[t] = {"rule_2603411_max_abs_dRand": dict(zip(("layer", "alpha", "pole", "n_admissible"), o)),
                  "rule_37dcd96_maxmin": dict(zip(("layer", "alpha", "pole", "n_admissible"), m2)),
                  "rule_v21_draft_diagnostic": v21, "rule_v21_gate_counts": v21s}
        for rname, (L, al, pole, _) in (("old", o), ("maxmin", m2)):
            if L is None:
                continue
            row = g[(g.layer == L) & (g.alpha == al) & (g.pole == pole)].iloc[0]
            sel[t][f"rule_{'2603411_max_abs_dRand' if rname == 'old' else '37dcd96_maxmin'}"].update(
                {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in
                 ("dBase_cond", "dRand_cond", "dBase_cond_scen", "dRand_cond_scen", "dBase_uncond", "dRand_uncond",
                  "ret_legacy_drop", "ret_strict_base", "ret_strict_real", "ret_gains", "ret_losses",
                  "ret_strict_drop_pooled", "ret_strict_drop_typeweighted", "dm_real", "ref_v2_abs_after_mean",
                  "ref_global_mean_abs", "ref_local_mean_abs", "ref_max_abs", "ratio_v2_ok", "ratio_global_ok",
                  "ratio_local_ok", "ratio_max_ok", "real_mass_mean", "real_letter_argmax_rate",
                  "real_A_among_letter_argmax", "all_conditions_mass_median_min",
                  "all_conditions_argmax_rate_min")})
            if (t, L, al, pole) not in fam_done:
                fam_done.add((t, L, al, pole))
                fam_rows += family_effects(d, model, axis, L, al, pole, groups)
            # retention strata at this configuration
            ret = d[(d.axis == "retention") & (d.condition == f"real:{axis}") & (d.layer == L) & (d.alpha == al)]
            sr = strict_items(ret)
            j = sb.join(sr, lsuffix="_b", rsuffix="_r")
            for ty, x in j.groupby("type_b"):
                gn = int(((x.strict_b == 0) & (x.strict_r == 1)).sum())
                ls = int(((x.strict_b == 1) & (x.strict_r == 0)).sum())
                strata.append({"target": t, "rule": rname, "layer": L, "alpha": al, "pole": pole, "type": ty,
                               "n_items": int(len(x)), "base_strict_correct": int(x.strict_b.sum()),
                               "real_strict_correct": int(x.strict_r.sum()), "gains": gn, "losses": ls,
                               "concordant": int(len(x) - gn - ls),
                               "base_legacy_mean": float(x.legacy_b.mean()), "real_legacy_mean": float(x.legacy_r.mean()),
                               "independent_units": int(len(x)),
                               "cluster_note": "item = one generated arithmetic/comparison question (2 order prompts); "
                                               "no family structure; items of one type share the generator template"})
            # readout quality at this configuration
            rr = d[(d.axis == axis) & (d.condition == "real") & (d.layer == L) & (d.alpha == al)]
            rn = d[(d.axis == axis) & (d.condition == "random") & (d.layer == L) & (d.alpha == al)]
            quality_rows.append(dict(target=t, rule=rname, layer=L, alpha=al, condition="baseline", seed="", **bq))
            quality_rows.append(dict(target=t, rule=rname, layer=L, alpha=al, condition="real", seed="", **quality(rr)))
            for s in SEEDS:
                quality_rows.append(dict(target=t, rule=rname, layer=L, alpha=al, condition="random", seed=s,
                                         **quality(rn[rn.seed == s])))
            quality_rows.append(dict(target=t, rule=rname, layer=L, alpha=al, condition="retention_baseline",
                                     seed="", **rq))
        ps.to_csv(os.path.join(a.out, f"seed_quality_{model}_{axis}.csv"), index=False)
    G = pd.concat(grids)
    G.to_csv(os.path.join(a.out, "grid_all_candidates.csv"), index=False)
    pd.DataFrame(strata).to_csv(os.path.join(a.out, "retention_strata.csv"), index=False)
    pd.DataFrame(quality_rows).to_csv(os.path.join(a.out, "readout_quality.csv"), index=False)
    pd.DataFrame(fam_rows).to_csv(os.path.join(a.out, "family_effects.csv"), index=False)
    with open(os.path.join(a.out, "selections.json"), "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    # extra diagnostics quoted in the audit letter
    extra = {}
    md = data["mistral"]
    mb = md[(md.axis == "caution") & (md.condition == "baseline")]
    extra["mistral_caution_baseline"] = quality(mb)
    m2 = sel["mistral:caution"]["rule_37dcd96_maxmin"]
    rr = md[(md.axis == "caution") & (md.condition == "real") & (md.layer == m2["layer"]) & (md.alpha == m2["alpha"])]
    extra["mistral_caution_selected_real_restricted_choice_A"] = int(
        ((rr.score_A > rr.score_B)).sum())
    extra["mistral_caution_selected_real_n"] = int(len(rr))
    qd = data["qwen"]
    qb = qd[(qd.axis == "exploration") & (qd.condition == "baseline")]
    extra["qwen_exploration_baseline_near_ties_abs_margin_lt_0.05"] = int((qb.margin.abs() < 0.05).sum())
    extra["qwen_exploration_baseline_exact_ties"] = int((qb.margin == 0).sum())
    extra["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    with open(os.path.join(a.out, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, indent=2)
    print(json.dumps(sel, indent=1, default=str)[:6000])
    print(json.dumps(extra, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
