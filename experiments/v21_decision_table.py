"""Calculations for docs/v2.1/decision_table_DRAFT.md (reviewer's letter, 25.12.2026). No model, no data, no test items.

  python experiments/v21_decision_table.py families   # 1  G x independent sources; curator effort (ASSUMED minutes)
  python experiments/v21_decision_table.py joint      # 2  two multiplicity schemes x gate x effects x Mistral in/out
  python experiments/v21_decision_table.py fwer       # 2  error of the target claim under both schemes
  python experiments/v21_decision_table.py ni_size    # 3  size of every NI test, incl. rare / one-type losses
  python experiments/v21_decision_table.py ni_power   # 3  power versus number of templates
  python experiments/v21_decision_table.py ni_extra   # 3  fixed-benchmark claim (templates fixed); choice of the bet
  python experiments/v21_decision_table.py summary    #    one table (needs the CSVs above)
  python experiments/v21_decision_table.py            # everything, in order

Every cell has its own generator seeded by (SEED, part, cell key), so any single cell can be re-run alone.
Output: results/v2.1/decision_table/. mc_se = Monte Carlo standard error.
"""
from __future__ import annotations
import math, os, sys, zlib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from v21_power import binom_crit, holm_reject, strat_score_z          # noqa: E402
from v21_design_checks import cluster_t_p, sim_clusters               # noqa: E402
from nmvec.confirm21 import NI_BET                                    # noqa: E402
from nmvec.stats import SCORE_NI_CALIBRATION                          # noqa: E402

SEED = 20261225
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v2.1", "decision_table")
H, M = 6, .05
A3, A9 = .05 / 3, .05 / 9
NV = 32                                                               # selection-validation families per axis
GATES = {"22/32": 22, "18/32": 18, "none": 0}


def rng_for(*key):
    return np.random.default_rng([SEED, zlib.crc32(repr(key).encode())])


def save(name, rows):
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, name + ".csv"), index=False, float_format="%.6g")
    print("\n##", name); print(d.round(4).to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------------------- 1 families
def count_pmf(theta, rho, m):
    """successes among the m families of one source: beta-binomial, ICC rho (rho = 1: all or none)."""
    if rho == 0 or m == 1:
        return stats.binom.pmf(np.arange(m + 1), m, theta)
    if rho == 1:
        p = np.zeros(m + 1); p[0], p[m] = 1 - theta, theta
        return p
    c = (1 - rho) / rho
    return stats.betabinom.pmf(np.arange(m + 1), m, theta * c, (1 - theta) * c)


def exact_reject(G, S, theta, rho, k):
    """P(at least k of G families succeed), S independent sources with G / S families each (exact convolution)."""
    one, tot = count_pmf(theta, rho, G // S), np.ones(1)
    for _ in range(S):
        tot = np.convolve(tot, one)
    return float(tot[k:].sum())


def families():
    rows = []
    for G in (64, 96, 128):
        for per in (1, 2, 8):
            S = G // per
            for rho in ((0,) if per == 1 else (0, .1, .2, .5, 1)):
                r = {"G": G, "families_per_source": per, "independent_sources": S, "icc": rho}
                for lab, a in (("a3", A3), ("a9", A9)):
                    k = binom_crit(G, a)
                    r |= {f"nominal_{lab}": a, f"k_{lab}": k, f"size_{lab}": exact_reject(G, S, .5, rho, k)}
                    r |= {f"power{t}_{lab}": exact_reject(G, S, t, rho, k) for t in (.7, .75, .8)}
                rows.append(r)
    save("1_families_sources_exact", rows)
    # Curator effort. The minutes are PLANNING ASSUMPTIONS, nobody has measured them: replace after a pilot.
    rows = []
    for G in (64, 96, 128):
        fam = 24 + 16 + NV + G
        for lab, author, review, rejected in (("low", 20, 5, .10), ("mid", 40, 10, .25), ("high", 60, 15, .40)):
            h = fam / (1 - rejected) * (author + 2 * review) / 60
            r = {"G_sealed": G, "families_per_axis_all_splits": fam, "families_two_axes": 2 * fam,
                 "sources_two_axes_1_per_source": 2 * fam, "sources_two_axes_2_per_source": fam, "assumption": lab,
                 "min_author": author, "min_per_review_x2": review, "share_rejected": rejected,
                 "hours_families_two_axes": 2 * h}
            # retention templates: sealed only, 6 types; assumed a quarter of the family effort per template
            for T in (30, 50, 60):
                r[f"hours_templates_T{T}"] = 6 * T / (1 - rejected) * (author + 2 * review) / 60 / 4
            rows.append(r)
    save("1_curator_effort_ASSUMED", rows)


# ------------------------------------------------------------------------------------------------- 3 NI tests
def ni_tests(g, l_, m):
    """dict name -> p (reps,). g, l_: reps x H x T gains / losses per template of m items."""
    T = g.shape[2]
    x = (g - l_) / m
    N = H * T
    xb = x.mean((1, 2))
    ps = np.minimum(1, stats.norm.sf(strat_score_z(g.sum(2), l_.sum(2), np.full(H, T * m), M, H)) * SCORE_NI_CALIBRATION)
    pt = np.minimum(1, cluster_t_p(x) * SCORE_NI_CALIBRATION)
    up = xb > -M
    hoef = np.where(up, np.exp(-N * (xb + M) ** 2 / 2), 1.)                    # range 2
    y, y0 = np.clip((xb + 1) / 2, 1e-12, 1 - 1e-12), (1 - M) / 2
    kl = np.where(up, np.exp(-N * (y * np.log(y / y0) + (1 - y) * np.log((1 - y) / (1 - y0)))), 1.)
    v = ((x - x.mean((1, 2), keepdims=True)) ** 2).sum((1, 2)) / (N - 1)       # Maurer & Pontil 2009, range 2
    # invert xb + M = sqrt(2 v u / N) + 14 u / (3 (N - 1)), u = ln(2 / p), for sqrt(u)
    a, b = 14 / (3 * (N - 1)), np.sqrt(2 * v / N)
    s = (-b + np.sqrt(b * b + 4 * a * np.maximum(xb + M, 0))) / (2 * a)
    eb = np.where(up, np.minimum(1, 2 * np.exp(-s * s)), 1.)
    bet = np.exp(-np.maximum(np.log1p(NI_BET * (x + M)).sum((1, 2)), 0))
    return {"item_score_cal": ps, "template_t_cal": pt, "max_rule_24_12": np.maximum(ps, pt), "hoeffding": hoef,
            "chernoff_kl": kl, "emp_bernstein": eb, "betting": bet}


def draw_two_point(rng, b, T, m, freq, hit, noise):
    """template j of type h is bad with probability freq[h] and then loses `hit`; symmetric item noise otherwise.
    noise = 0: every item of a bad template loses with probability hit."""
    bad = rng.random((b, H, T)) < np.asarray(freq)[None, :, None]
    pl = np.where(bad, hit * (1 - noise) + noise * (1 - hit), noise)           # keeps pl - pg = hit * (1 - noise) ...
    pg = np.where(bad, noise * (1 - hit), noise)                                # ... in bad, 0 in good templates
    g = rng.binomial(m, pg)
    return g, rng.binomial(m - g, np.clip(pl / (1 - pg), 0, 1)), hit


def ni_size():
    rows, reps = [], 100_000
    sc = [("homogeneous", None, 0.), ("spread SD 6 pp", None, .06), ("spread SD 8 pp", None, .08)]
    for f, hit, lab in ((.05, 1., "5% of templates lose 100 pp"), (.10, .5, "10% of templates lose 50 pp (reviewer)"),
                        (.25, .2, "25% of templates lose 20 pp")):
        sc.append((lab, [f] * H, hit))
    sc += [("one type: 30% of templates lose 100 pp", [.3, 0, 0, 0, 0, 0], 1.),
           ("one type: 60% of templates lose 50 pp", [.6, 0, 0, 0, 0, 0], .5)]
    for T, m in ((30, 10), (50, 6), (60, 10)):
        for lab, freq, par in sc:
            rng, acc, n = rng_for("ni_size", T, m, lab), {}, 0
            while n < reps:
                if freq is None:
                    g, l_ = sim_clusters(rng, 5000, T, m, .20, -M, par)
                else:
                    g, l_, _ = draw_two_point(rng, 5000, T, m, freq, par, 0.)
                for k, p in ni_tests(g, l_, m).items():
                    acc[k] = acc.get(k, 0) + np.array([(p <= A3).sum(), (p <= A9).sum()])
                n += 5000
            for i, (an, a) in enumerate((("a/3", A3), ("a/9", A9))):
                rows.append({"templates": T, "items": m, "null_scenario_true_loss_5pp": lab, "level": an, "nominal": a,
                             **{k: v[i] / n for k, v in acc.items()}, "mc_se_at_nominal": math.sqrt(a * (1 - a) / n)})
    save("3_ni_size", rows)
    # reviewer's 0.9^30 and its counterpart for the pooled design; necessary number of templates for ANY valid test
    save("3_ni_arithmetic", [{"quantity": "P(no bad template), one type, 30 templates", "value": .9 ** 30},
                             {"quantity": "P(no bad template), 6 types x 30 = 180 templates", "value": .9 ** 180},
                             *({"quantity": f"min templates per type for any valid test, flawless data, {n}",
                                "value": math.ceil(math.log(a) / math.log(1 - M) / H)} for n, a in (("a/3", A3), ("a/9", A9)))])


def ni_power():
    rows, reps = [], 10_000
    for T, m in ((20, 15), (30, 10), (40, 8), (50, 6), (60, 5), (60, 10), (80, 10), (120, 5), (300, 5)):
        for q, sd in ((.20, .06), (.10, .03)):
            for mu in (0., -.01, -.02, -.03):
                rng, acc = rng_for("ni_power", T, m, q, mu), {}
                for _ in range(reps // 2000):
                    g, l_ = sim_clusters(rng, 2000, T, m, q, mu, sd)
                    for k, p in ni_tests(g, l_, m).items():
                        acc[k] = acc.get(k, 0) + np.array([(p <= A3).sum(), (p <= A9).sum()])
                for i, an in enumerate(("a/3", "a/9")):
                    rows.append({"templates": T, "items": m, "items_per_type": T * m, "discordance": q, "template_sd": sd,
                                 "true_change": mu, "level": an, **{k: v[i] / reps for k, v in acc.items()}})
    save("3_ni_power", rows)


def ni_extra(reps=100_000):
    """(a) claim limited to the FIXED templates: the bad templates are the same in every replication, only items are
    resampled. (b) power of the betting test for other bets (the bet was chosen here, before any v2.1 data)."""
    rows = []
    for T, m in ((30, 10), (60, 10)):
        for lab, nbad, hit in (("none bad, homogeneous", 0, 0.), ("10% fixed templates lose 50 pp", T // 10, .5),
                               ("20% fixed templates lose 25 pp", T // 5, .25)):
            rng, acc, n = rng_for("fixed", T, m, lab), np.zeros(4), 0
            pl = np.full((5000, H, T), .125 if nbad == 0 else .02)
            pg = np.full((5000, H, T), .075 if nbad == 0 else .02)
            pl[:, :, :nbad] += hit
            while n < reps:
                g = rng.binomial(m, pg)
                p = ni_tests(g, rng.binomial(m - g, pl / (1 - pg)), m)
                acc += [(p[k] <= a).sum() for k in ("item_score_cal", "betting") for a in (A3, A9)]
                n += 5000
            rows.append({"templates": T, "items": m, "fixed_scenario_true_loss_5pp": lab, "score_cal_a3": acc[0] / n,
                         "score_cal_a9": acc[1] / n, "betting_a3": acc[2] / n, "betting_a9": acc[3] / n})
    save("3_ni_fixed_benchmark_size", rows)
    rows = []
    for T, m in ((30, 10), (50, 6), (60, 10)):
        for mu in (0., -.01, -.02):
            g, l_ = sim_clusters(rng_for("bet", T, m, mu), 10_000, T, m, .20, mu, .06)
            x = ((g - l_) / m).reshape(10_000, -1) + M
            rows.append({"templates": T, "items": m, "true_change": mu,
                         **{f"bet_{b}": (np.log1p(b * x).sum(1) >= -math.log(A3)).mean() for b in (.5, .7, .8, .9, 1.)}})
    save("3_bet_sensitivity_a3", rows)


# ------------------------------------------------------------------------------------------------- 2 joint power
IDX = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]            # qwen:caution, mistral:caution, qwen:exploration


def ni_pool(rng, reps, T, m, mu, kind):
    out = []
    for _ in range(math.ceil(reps / 2000)):
        g, l_ = sim_clusters(rng, 2000, T, m, .20, mu, .06 if kind == "betting" else 0.)
        out.append(ni_tests(g, l_, m)[kind])
    return np.concatenate(out)[:reps]


def success(rng, reps, n, thetas, r=.5):
    """reps x n x J indicators (float32 Gaussian copula) that D exceeds .05 for J endpoints on the same families."""
    J, cut = len(thetas), stats.norm.ppf(thetas).astype("f4")
    out = np.zeros((reps, n, J), bool)
    for i in range(0, reps, 2000):
        z = math.sqrt(r) * rng.standard_normal((2000, n, 1), "f4") + math.sqrt(1 - r) * rng.standard_normal((2000, n, J), "f4")
        out[i:i + 2000] = z < cut
    return out


def verdicts(p9):
    h9 = holm_reject(p9)
    h9 = np.stack([h9[:, i].all(1) for i in IDX], 1)
    i3 = holm_reject(np.stack([p9[:, i].max(1) for i in IDX], 1))
    assert not (h9 & ~i3).any()                    # iut_holm3 dominates, see confirm21.decide
    return {"holm9": h9, "iut3": i3}


def joint(reps=20_000):
    rows = []
    NI = {"score_24_12 (300 iid)": (300, 1, "item_score_cal"), "betting 50x6": (50, 6, "betting"),
          "betting 60x10": (60, 10, "betting")}
    pools = {(d, mu): np.stack([ni_pool(rng_for("pool", d, mu, t), reps, *NI[d][:2], mu, NI[d][2]) for t in range(3)], 1)
             for d in NI for mu in (0., -.01, -.02)}
    # (theta_B, theta_R) for caution and for exploration
    for (cB, cR), (eB, eR) in (((.80, .80),) * 2, ((.75, .75),) * 2, ((.80, .70),) * 2, ((.70, .70),) * 2,
                               ((.80, .80), (.80, .65)), ((.80, .70), (.80, .50))):
        rng = rng_for("joint", cB, cR, eB, eR)
        c, e = success(rng, reps, 128, [cB, cR, cB, cR]), success(rng, reps, 128, [eB, eR])
        cv, ev = success(rng, reps, NV, [cR, cR]).sum(1), success(rng, reps, NV, [eR]).sum(1)
        val = np.concatenate([cv, ev], 1)          # validation counts of D_R > .05 in IDX order
        for G in (64, 96, 128):
            pv = stats.binom.sf(np.concatenate([c[:, :G].sum(1), e[:, :G].sum(1)], 1) - 1, G, .5)
            for d in NI:
                for mu in (0., -.01, -.02):
                    p0 = np.concatenate([pv, pools[d, mu]], 1)
                    for mistral in ("out", "in"):
                        for gate, kmin in GATES.items():
                            p, alive = p0.copy(), val >= kmin
                            if mistral == "out":
                                alive[:, 1] = False
                            for t in range(3):
                                p[np.ix_(~alive[:, t], IDX[t])] = 1.
                            for scheme, v in verdicts(p).items():
                                rows.append({"G": G, "ni_design": d, "true_retention_change": mu, "mistral": mistral, "gate": gate,
                                             "scheme": scheme, "caution_thB": cB, "caution_thR": cR, "expl_thB": eB, "expl_thR": eR,
                                             "P_qwen_caution": v[:, 0].mean(), "P_qwen_exploration": v[:, 2].mean(),
                                             "P_both_qwen": (v[:, 0] & v[:, 2]).mean(), "P_any_qwen": (v[:, 0] | v[:, 2]).mean(),
                                             "P_gate_stops_caution": 1 - (val[:, 0] >= kmin).mean()})
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "2_joint_power.csv"), index=False, float_format="%.6g")
    print("2_joint_power rows:", len(d), " max mc_se:", .5 / math.sqrt(reps))
    save("2_gate_operating_characteristics", [{"gate": g, "theta_R": t, "P_pass": float(stats.binom.sf(k - 1, NV, t))}
                                               for g, k in GATES.items() for t in (.5, .6, .65, .7, .75, .8)])


def fwer(reps=200_000):
    """P(at least one FALSE target claim). A target claim is false if any one component null is true; the worst case is
    that component at its boundary and the other two certain to reject. `false` lists (target, false component)."""
    rows = []
    def ret_null(rng, n, kind):
        out = []
        for _ in range(math.ceil(n / 5000)):
            g, l_, _ = draw_two_point(rng, 5000, 30 if kind == "max_rule_24_12" else 60, 10, [.1] * H, .5, 0.)
            out.append(ni_tests(g, l_, 10)[kind])
        return np.concatenate(out)
    for lab, false, out_ in (("3 false (bank)", {0: "R", 1: "R", 2: "R"}, False), ("3 false (retention, rare loss)", {0: "N", 1: "N", 2: "N"}, False),
                             ("1 false (bank), 2 true", {0: "R"}, False), ("1 false (retention, rare loss), 2 true", {0: "N"}, False),
                             ("caution false (bank), exploration false (retention), Mistral out", {0: "R", 2: "N"}, True),
                             ("caution false (bank), exploration true, Mistral out", {0: "R"}, True)):
        for G in (64, 96, 128):
            for kind in ("max_rule_24_12", "betting"):
                if kind == "max_rule_24_12" and "N" not in false.values():
                    continue
                if kind == "max_rule_24_12" and G != 96:
                    continue
                rng = rng_for("fwer", lab, G, kind)
                n = 50_000 if "N" in false.values() else reps
                p = np.full((n, 9), 1e-12)
                if out_:
                    p[:, IDX[1]] = 1.
                for t, comp in false.items():
                    p[:, IDX[t][1 if comp == "R" else 2]] = (stats.binom.sf(rng.binomial(G, .5, n) - 1, G, .5) if comp == "R"
                                                            else ret_null(rng, n, kind))
                v = verdicts(p)
                rows.append({"case": lab, "G": G, "ni_test": kind if "N" in false.values() else "-",
                             **{f"FWER_{s}": x[:, list(false)].any(1).mean() for s, x in v.items()}, "limit": .05,
                             "mc_se_at_limit": math.sqrt(.05 * .95 / n)})
    save("2_fwer_target_claims", rows)


# ------------------------------------------------------------------------------------------------- one table
def summary():
    j = pd.read_csv(os.path.join(OUT, "2_joint_power.csv"), keep_default_na=False)
    f = pd.read_csv(os.path.join(OUT, "1_families_sources_exact.csv"))
    h = pd.read_csv(os.path.join(OUT, "1_curator_effort_ASSUMED.csv"))
    rows = []
    for G in (64, 96, 128):
        for gate in GATES:
            r = {"G_per_axis": G, "gate": gate}
            two = f[(f.G == G) & (f.families_per_source == 2)].set_index("icc")
            r |= {"sources_needed_sealed_per_axis": G, "size_a3_if_2_per_source_icc.2": two.size_a3[.2], "size_a3_if_2_per_source_icc1": two.size_a3[1]}
            for th in ((.8, .8), (.75, .75), (.8, .7), (.7, .7)):
                for s in ("holm9", "iut3"):
                    q = j[(j.G == G) & (j.gate == gate) & (j.scheme == s) & (j.mistral == "out") & (j.ni_design == "betting 60x10")
                          & (j.true_retention_change == -.01) & (j.caution_thB == th[0]) & (j.caution_thR == th[1]) & (j.expl_thR == th[1])]
                    assert len(q) == 1, len(q)
                    r[f"P_{th[0]}/{th[1]}_{s}"] = q.P_qwen_caution.iloc[0]
            hh = h[h.G_sealed == G].set_index("assumption").hours_families_two_axes
            r["person_hours_ASSUMED_low_mid_high"] = "/".join(f"{hh[a]:.0f}" for a in ("low", "mid", "high"))
            rows.append(r)
    save("0_decision_table", rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    parts = {"families": families, "ni_size": ni_size, "ni_power": ni_power, "ni_extra": ni_extra, "joint": joint, "fwer": fwer, "summary": summary}
    for w in sys.argv[1:] or list(parts):
        parts[w]()
