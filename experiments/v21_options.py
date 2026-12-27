"""Calculations for docs/v2.1/options_note_DRAFT.md (three questions left open on 26.12.2026). No model, no data, no items.

  python experiments/v21_options.py curator      # A  one fixed curator procedure: what the family test does and does not cover
  python experiments/v21_options.py fixed_size   # B  score NI test with FEW fixed templates, items drawn at random: size
  python experiments/v21_options.py fixed_power  # B  the same, power
  python experiments/v21_options.py joint        # B  effect of the retention variant on D2 (max p, Holm over 3 targets)
  python experiments/v21_options.py bank         # C  smallest random-direction bank for a rank test on a fixed set

Output: results/v2.1/options/. curator and bank are exact; the rest is Monte Carlo (seed below, own generator per cell).
"""
from __future__ import annotations
import math, os, sys
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import v21_decision_table as DT                                        # noqa: E402

DT.SEED = SEED = 20261227
DT.OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v2.1", "options")
save, rng_for, A3, A9, H, M = DT.save, DT.rng_for, DT.A3, DT.A9, DT.H, DT.M


def curator():
    rows = []
    for G in (64, 96, 128):
        k = DT.binom_crit(G, A3)
        for d in (0., .05, .10, .20, .30):
            # the curator is one draw from a population in which theta = .5 - d or .5 + d, equally often
            hi, lo = (float(stats.binom.sf(k - 1, G, .5 + s * d)) for s in (1, -1))
            # one curator, but families differ: half have theta .5 - d, half .5 + d (mean exactly .5), all independent
            pb = np.convolve(stats.binom.pmf(np.arange(G // 2 + 1), G // 2, .5 - d), stats.binom.pmf(np.arange(G // 2 + 1), G // 2, .5 + d))
            rows.append({"G": G, "k_a3": k, "theta_spread": d, "size_claim_about_this_procedure": float(pb[k:].sum()),
                         "size_claim_about_an_average_curator": (hi + lo) / 2})
    save("a_curator_claims", rows)
    save("a_minimum_curators", [{"level": n, "curators_if_theta_all_or_nothing": math.ceil(math.log(a) / math.log(.5))}
                                for n, a in (("a/3", A3), ("a/9", A9))])


def draw(rng, reps, pg, pl, T, m):
    g = rng.binomial(m, np.broadcast_to(pg, (reps, H, T)))
    return g, rng.binomial(m - g, np.clip(np.broadcast_to(pl / (1 - pg), (reps, H, T)), 0, 1))


SC = {}


def scenario(lab):
    def deco(f):
        SC[lab] = f
        return f
    return deco


@scenario("all templates lose 5 pp, 20% discordant")
def _(T): return np.full((H, T), .075), np.full((H, T), .125)


@scenario("one type loses 30 pp, no other change")
def _(T):
    pl = np.zeros((H, T)); pl[0] = .30
    return np.zeros((H, T)), pl


@scenario("one template in each type loses 5T pp, no other change")
def _(T):
    pl = np.zeros((H, T)); pl[:, 0] = .05 * T
    return np.zeros((H, T)), pl


@scenario("one type loses 30 pp, 4% noise elsewhere")
def _(T):
    pg, pl = np.full((H, T), .02), np.full((H, T), .02)
    pg[0], pl[0] = .02, .32
    return pg, pl


DES = ((5, 20), (5, 60), (5, 120), (10, 30))


def fixed_size(reps=200_000):
    rows = []
    for T, m in DES:
        for lab, f in SC.items():
            pg, pl = f(T)
            assert abs((pg - pl).mean() + M) < 1e-12
            rng, acc = rng_for("fs", T, m, lab), np.zeros(4)
            for _ in range(reps // 10_000):
                p = DT.ni_tests(*draw(rng, 10_000, pg, pl, T, m), m)
                acc += [(p[k] <= a).sum() for k in ("item_score_cal", "betting") for a in (A3, A9)]
            rows.append({"templates_per_type": T, "items_per_template": m, "null": lab,
                         **dict(zip(("score_a3", "score_a9", "betting_a3", "betting_a9"), acc / reps)), "mc_se_a3": math.sqrt(A3 * (1 - A3) / reps)})
    save("b_fixed_templates_size", rows)


def ret_p(key, reps, T, m, mu, kind):
    """discordance 20%; score: templates fixed and alike; betting: template SD 6 pp, as in the decision table"""
    rng, out = rng_for("rp", *key, T, m, mu, kind), []
    for _ in range(math.ceil(reps / 2000)):
        if kind == "betting":
            g, l_ = DT.sim_clusters(rng, 2000, T, m, .20, mu, .06)
        else:
            g, l_ = draw(rng, 2000, np.full((H, T), (.2 + mu) / 2), np.full((H, T), (.2 - mu) / 2), T, m)
        out.append(DT.ni_tests(g, l_, m)[kind])
    return np.concatenate(out)[:reps]


def fixed_power(reps=40_000):
    save("b_fixed_templates_power", [{"templates_per_type": T, "items_per_template": m, "items_total": H * T * m, "templates_total": H * T,
                                     **{f"power_a3_loss{-round(mu * 100)}pp": (ret_p(("fp",), reps, T, m, mu, "item_score_cal") <= A3).mean()
                                        for mu in (0., -.01, -.02, -.03)}} for T, m in DES])


def joint(reps=20_000):
    """as v21_decision_table.joint: gate 18/32, copula .5, both Qwen targets alike, Mistral out, max p + Holm 3."""
    rows = []
    V = {"descriptive (two tests)": None, "fixed templates 5x60, score": (5, 60, "item_score_cal"), "sources 60x10, betting": (60, 10, "betting")}
    for th in ((.8, .8), (.75, .75), (.8, .7), (.7, .7)):
        rng = rng_for("j", th)
        c, e = DT.success(rng, reps, 128, [*th, *th]), DT.success(rng, reps, 128, list(th))
        val = np.concatenate([DT.success(rng, reps, DT.NV, [th[1]] * 2).sum(1), DT.success(rng, reps, DT.NV, [th[1]]).sum(1)], 1)
        for G in (64, 96):
            pv = stats.binom.sf(np.concatenate([c[:, :G].sum(1), e[:, :G].sum(1)], 1) - 1, G, .5)
            for name, d in V.items():
                for mu in ((None,) if d is None else (-.01, -.02)):
                    ni = np.zeros((reps, 3)) if d is None else np.stack([ret_p(("j", t), reps, *d[:2], mu, d[2]) for t in range(3)], 1)
                    p, alive = np.concatenate([pv, ni], 1), val >= 18
                    alive[:, 1] = False
                    for t in range(3):
                        p[np.ix_(~alive[:, t], DT.IDX[t])] = 1.
                    rows.append({"retention": name, "true_loss_pp": "any" if mu is None else -mu * 100, "thB": th[0], "thR": th[1], "G": G,
                                 "P_qwen_caution": DT.verdicts(p)["iut3"][:, 0].mean()})
    save("b_joint_by_retention_variant", rows)


def bank():
    rows = []
    for n, a in (("a/3, three targets", Fraction(1, 60)), ("a/2, two targets", Fraction(1, 40)), ("a, one target", Fraction(1, 20))):
        K = math.ceil(1 / a) - 1
        rows.append({"level": n, "minimum_K": K, "smallest_p": 1 / (K + 1), "K_that_tolerates_one_better_random_direction": math.ceil(2 / a) - 1})
    rows.append({"level": "current bank", "minimum_K": 20, "smallest_p": 1 / 21, "K_that_tolerates_one_better_random_direction": np.nan})
    save("c_random_bank_rank_test", rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    parts = {"curator": curator, "fixed_size": fixed_size, "fixed_power": fixed_power, "joint": joint, "bank": bank}
    for w in sys.argv[1:] or list(parts):
        parts[w]()
