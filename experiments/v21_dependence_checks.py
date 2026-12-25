"""Checks for the reviewer's third letter (25.12.2026): what the betting NI test and the binomial family test do when
their independence assumption fails, and what source-level independence costs. No model, no data, no test items.

  python experiments/v21_dependence_checks.py numeric      # log-sum versus exact rational product; extreme inputs
  python experiments/v21_dependence_checks.py dep_ni       # templates of one source are dependent: exact size
  python experiments/v21_dependence_checks.py dep_families # same for families, incl. very large G: exact size
  python experiments/v21_dependence_checks.py prespec      # bet chosen after the data; stopping early: exact
  python experiments/v21_dependence_checks.py sources_t1 sources_t6a sources_t6b   # power versus number of independent sources
  python experiments/v21_dependence_checks.py joint_0pp joint_1pp joint_2pp   # P(confirm the target) with source-level retention designs
  python experiments/v21_dependence_checks.py pilot        # what a small curator pilot can and cannot measure
  python experiments/v21_dependence_checks.py              # everything

"exact" = finite sums, no Monte Carlo. Monte Carlo cells have their own generator seeded by (SEED, cell key).
Output: results/v2.1/dependence_checks/.
"""
from __future__ import annotations
import math, os, random, sys
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import v21_decision_table as DT                                        # noqa: E402
from nmvec.confirm21 import NI_BET                                     # noqa: E402
from nmvec.stats import cluster_betting_ni                             # noqa: E402

DT.SEED = SEED = 20261226
DT.OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v2.1", "dependence_checks")
save, rng_for, count_pmf, exact_reject = DT.save, DT.rng_for, DT.count_pmf, DT.exact_reject
H, M, A3, A9 = DT.H, DT.M, DT.A3, DT.A9


def numeric():
    rnd, rows = random.Random(SEED), []
    bet, mar = Fraction(9, 10), Fraction(1, 20)
    for lab, n, draw in (("360 clusters, mixed", 360, lambda: Fraction(rnd.randint(-10, 10), 10)),
                         ("360 clusters, near the null", 360, lambda: Fraction(rnd.choice([-1, 0, 0, 0, 1, -1]), 10)),
                         ("360 clusters, no change", 360, lambda: Fraction(0)),
                         ("360 clusters, all -1", 360, lambda: Fraction(-1)),
                         ("600 clusters, all -1", 600, lambda: Fraction(-1)),
                         ("20000 clusters, all +1", 20000, lambda: Fraction(1))):
        x = [draw() for _ in range(n)]
        e = Fraction(1)
        for v in x:
            e *= 1 + bet * (v + mar)
        log_exact = (math.log(e.numerator) - math.log(e.denominator))
        r = cluster_betting_ni({"all": [float(v) for v in x]}, .05, .9)
        y = [float(v) for v in x]; rnd.shuffle(y)
        r2 = cluster_betting_ni({"all": y}, .05, .9)
        with np.errstate(over="ignore", under="ignore"):
            naive = float(np.prod(1 + .9 * (np.array(y) + .05)))
        rows.append({"case": lab, "log_e_exact": log_exact, "log_e_code": r["log_e"], "abs_error": abs(r["log_e"] - log_exact),
                     "p_code": r["p"], "order_changes_p": r["p"] != r2["p"], "naive_product": naive})
    save("numeric_stability", rows)


def bad_pmf(S, per, f, rho):
    """number of bad units among S * per, S independent sources, within-source ICC rho (exact convolution)."""
    one, tot = count_pmf(f, rho, per), np.ones(1)
    for _ in range(S):
        tot = np.convolve(tot, one)
    return tot


def dep_ni():
    """True mean change is exactly -5 pp: a share f of templates loses `hit`, others unchanged. Each source writes `per`
    templates and its templates share fate with ICC rho. `template` = the wrong cluster, `source` = the right one."""
    rows = []
    good = math.log1p(NI_BET * M)
    for N, pers in ((360, (1, 2, 5, 10, 30, 60)), (3600, (1, 10, 100, 600))):
        for f, hit in ((.10, .5), (.05, 1.), (.25, .2)):
            bad = math.log1p(NI_BET * (M - hit))
            for per in pers:
                for rho in ((0.,) if per == 1 else (.2, .5, 1.)):
                    S = N // per
                    pmf = bad_pmf(S, per, f, rho)
                    k = np.arange(len(pmf))
                    r = {"templates_total": N, "templates_per_source": per, "sources": S, "icc": rho,
                         "null": f"{f:.0%} of templates lose {hit * 100:.0f} pp"}
                    for lab, a in (("a3", A3), ("a9", A9)):
                        r[f"size_cluster_template_{lab}"] = float(pmf[(N - k) * good + k * bad >= -math.log(a)].sum())
                    # source as cluster: X_s = -hit * (bad templates of s) / per; convolution on a fine grid is not needed at
                    # rho = 1 (two-point); for rho < 1 use Monte Carlo
                    if rho in (0., 1.):
                        ps = stats.binom.pmf(np.arange(S + 1), S, f)
                        j = np.arange(S + 1)
                        ls = (S - j) * good + j * bad
                    else:
                        rng, reps = rng_for("dep_ni", N, f, per, rho), 20_000
                        c = (1 - rho) / rho
                        w = np.log1p(NI_BET * (M - hit * np.arange(per + 1) / per))
                        cnt = rng.multinomial(S, count_pmf(f, rho, per) / count_pmf(f, rho, per).sum(), reps)
                        ls, ps = cnt @ w, np.full(reps, 1 / reps)
                    for lab, a in (("a3", A3), ("a9", A9)):
                        r[f"size_cluster_source_{lab}"] = float(ps[ls >= -math.log(a)].sum())
                    rows.append(r)
    save("ni_size_dependent_templates", rows)


def dep_families():
    rows = []
    for G in (64, 96, 128, 960, 3840):
        for per, rho in ((1, 0), (2, .2), (2, .5), (2, 1), (8, .2), (8, 1)):
            k = DT.binom_crit(G, A3)
            rows.append({"G": G, "families_per_source": per, "sources": G // per, "icc": rho, "k_a3": k,
                         "size_a3": exact_reject(G, G // per, .5, rho, k)})
    # number of sources fixed, families per source grow
    for G in (96, 960, 3840):
        k = DT.binom_crit(G, A3)
        rows.append({"G": G, "families_per_source": G // 24, "sources": 24, "icc": .2, "k_a3": k,
                     "size_a3": exact_reject(G, 24, .5, .2, k)})
    save("family_size_dependent_sources", rows)


def prespec():
    """(a) bet chosen AFTER the data (largest E over a grid): exact size in two-point nulls. (b) looking after every task
    type instead of once: exact, two types whose true changes average exactly -5 pp."""
    rows, grid = [], np.arange(.05, 1.0501, .05)
    for f, hit in ((.10, .5), (.05, 1.), (.25, .2), (.5, .1)):
        for N in (180, 360):
            k = np.arange(N + 1)
            ll = np.stack([(N - k) * math.log1p(b * M) + k * math.log1p(b * (M - hit)) for b in grid])
            pm = stats.binom.pmf(k, N, f)
            fixed = (N - k) * math.log1p(.9 * M) + k * math.log1p(.9 * (M - hit))
            rows.append({"templates": N, "null": f"{f:.0%} of templates lose {hit * 100:.0f} pp", "nominal": A3,
                         "size_bet_0.9_fixed": pm[fixed >= -math.log(A3)].sum(),
                         "size_best_bet_after_data": pm[ll.max(0) >= -math.log(A3)].sum(),
                         "mean_E_fixed": (pm * np.exp(fixed)).sum(), "mean_E_best_bet": (pm * np.exp(ll.max(0))).sum()})
    save("bet_after_data", rows)
    rows, good = [], math.log1p(.9 * M)
    for J in (30, 60):
        # types 1..5 unchanged; in type 6 a share .30 of templates loses 100 pp, so the mean change is exactly -5 pp
        k = np.arange(J + 1)
        final = stats.binom.pmf(k, J, .30)[(6 * J - k) * good + k * math.log1p(.9 * (M - 1)) >= -math.log(A3)].sum()
        early = 1. if 5 * J * good >= -math.log(A3) else final              # E after five unchanged types is deterministic
        rows += [{"templates_per_type": J, "true_mean_change": -.05, "analysis": a, "P_false_claim": v}
                 for a, v in (("once, all six types", final), ("after each type, stop at success", early))]
    save("early_stopping_by_type", rows)


def draw_x(rng, reps, S, tps, m, mu, sd, rho, q=.20):
    """S sources, each writes `tps` templates of m items. Template effects: SD sd, share rho of the variance common to the
    source (uniform components). Returns source means (reps x S)."""
    u = math.sqrt(3) * sd
    off = math.sqrt(rho) * rng.uniform(-u, u, (reps, S, 1)) + math.sqrt(1 - rho) * rng.uniform(-u, u, (reps, S, tps))
    pg, pl = np.clip((q + mu + off) / 2, 0, 1), np.clip((q - mu - off) / 2, 0, 1)
    g = rng.binomial(m, pg)
    return ((g - rng.binomial(m - g, np.minimum(1, pl / (1 - pg)))) / m).mean(2)


def sources(tps, Ss, tag, reps=10_000):
    rows = []
    for S in Ss:
        for mu in (0., -.01, -.02, -.03):
            r = {"independent_sources": S, "templates_per_source": tps, "templates_total": S * tps, "items_total": S * tps * 10,
                 "true_change": mu}
            xs = np.concatenate([draw_x(rng_for("src", S, tps, mu, i), 1000, S, tps, 10, mu, .06, .5) for i in range(reps // 1000)])
            for b in (.9, 1.):
                r[f"power_a3_bet{b}"] = (np.log1p(b * (xs + M)).sum(1) >= -math.log(A3)).mean()
            rows.append(r)
    save(f"ni_power_by_sources_{tag}", rows)
    save("ni_minimum_sources", [{"level": n, "minimum_sources_any_valid_test_flawless_data": math.ceil(math.log(a) / math.log(1 - M)),
                                 "minimum_sources_betting_0.9_flawless_data": math.ceil(-math.log(a) / math.log1p(.9 * M))}
                                for n, a in (("a/3", A3), ("a/2", .025), ("a", .05), ("a/9", A9))])


def joint(mu, reps=20_000):
    """Same model as v21_decision_table.joint (validation gate, copula .5, both Qwen targets alike, Mistral out, max p +
    Holm 3); only the retention design differs. G families = G sources per axis."""
    rows = []
    des = {"360 sources x 1 template": (360, 1), "240 sources x 6 templates": (240, 6), "180 sources x 6 templates": (180, 6),
           "150 sources x 6 templates": (150, 6), "120 sources x 6 templates": (120, 6), "96 sources x 6 templates": (96, 6)}
    pool = {}
    for d, (S, tps) in des.items():
        xs = [np.concatenate([draw_x(rng_for("jp", d, mu, t, i), 1000, S, tps, 10, mu, .06, .5) for i in range(reps // 1000)])
              for t in (0, 1)]
        pool[d] = np.stack([np.minimum(1, np.exp(-np.log1p(NI_BET * (x + M)).sum(1))) for x in (xs[0], xs[0], xs[1])], 1)
    for th in ((.8, .8), (.8, .7)):
        rng = rng_for("joint3", th, mu)
        c, e = DT.success(rng, reps, 128, [*th, *th]), DT.success(rng, reps, 128, list(th))
        val = np.concatenate([DT.success(rng, reps, DT.NV, [th[1]] * 2).sum(1), DT.success(rng, reps, DT.NV, [th[1]]).sum(1)], 1)
        for G in (64, 96, 128):
            pv = stats.binom.sf(np.concatenate([c[:, :G].sum(1), e[:, :G].sum(1)], 1) - 1, G, .5)
            for d in des:
                p, alive = np.concatenate([pv, pool[d]], 1), val >= 18
                alive[:, 1] = False
                for t in range(3):
                    p[np.ix_(~alive[:, t], DT.IDX[t])] = 1.
                rows.append({"retention_design": d, "true_retention_change": mu, "thB": th[0], "thR": th[1], "G": G, "gate": "18/32",
                             "P_qwen_caution_iut3": DT.verdicts(p)["iut3"][:, 0].mean()})
    save(f"joint_power_source_level_loss{round(-mu * 100)}pp", rows)


def pilot():
    """Exact Clopper-Pearson width for the rejection share, and the relative width of mean minutes per unit."""
    rows = []
    for n in (12, 24, 48):
        for rej in (.125, .25, .375):
            k = round(n * rej)
            lo, hi = (stats.beta.ppf(.025, k, n - k + 1) if k else 0.), stats.beta.ppf(.975, k + 1, n - k)
            rows.append({"units": n, "rejected": k, "share": k / n, "ci95_low": lo, "ci95_high": hi,
                         "mean_minutes_ci95_halfwidth_if_CV_0.5": stats.t.ppf(.975, n - 1) * .5 / math.sqrt(n)})
    save("pilot_precision", rows)
    # person-hours of the proposed pilot under the same ASSUMED minutes as 1_curator_effort_ASSUMED.csv
    save("pilot_effort_ASSUMED", [{"assumption": a, "families": 24, "templates": 24,
                                   "hours": 24 * (w + 2 * r) / 60 * 1.25} for a, w, r in (("low", 20, 5), ("mid", 40, 10), ("high", 60, 15))])


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    parts = {"numeric": numeric, "dep_ni": dep_ni, "dep_families": dep_families, "prespec": prespec, "sources_t1": lambda: sources(1, (60, 80, 96, 120, 150, 180, 240, 360), "t1"),
             "sources_t6a": lambda: sources(6, (60, 80, 96, 120, 150, 180), "t6a"), "sources_t6b": lambda: sources(6, (240, 360), "t6b"),
             "joint_0pp": lambda: joint(0.), "joint_1pp": lambda: joint(-.01), "joint_2pp": lambda: joint(-.02), "pilot": pilot}
    for w in sys.argv[1:] or list(parts):
        parts[w]()
