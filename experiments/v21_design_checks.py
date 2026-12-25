"""Three design checks requested by the reviewer (letter received 2026-12-24). No model, no test items.

  1  G = 64 families per axis: exact power / size, what it can and cannot support, planning uncertainty,
     and what happens when families are not independent (shared author / template source).
  2  Joint power: ALL three hypotheses of a target (and all 9), under dependence between endpoints, for the
     fixed-9 Holm and for Holm over 3 targets with an intersection-union p (max of the three components).
  3  NI test under clustering of retention items by question template: size and power of the item-level
     score test versus cluster-level tests.

  python experiments/v21_design_checks.py            # writes results/v2.1/design_checks/
"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from v21_power import A9, binom_crit, binom_power, min_G, holm_reject, strat_score_z  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v2.1", "design_checks")
R = 100_000
SCORE_INFLATE = A9 / 0.005          # protocol: alpha' = .005 at the .05/9 step -> multiply p by this


def save(name, rows):
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print("\n##", name); print(d.round(4).to_string(index=False), flush=True)
    return d


def betabin(rng, G, theta, S, rho, reps):
    """families from S equal sources; source-level theta ~ Beta with mean theta and ICC rho."""
    m = G // S
    if rho == 0:
        return rng.binomial(G, theta, reps)
    c = (1 - rho) / rho
    return rng.binomial(m, rng.beta(theta * c, (1 - theta) * c, (reps, S))).sum(1)


# ------------------------------------------------------------------------------------------------- 1
def part1():
    rows = []
    for G in (48, 64, 80, 96, 128, 288):
        for name, a in (("a/9", .05 / 9), ("a/3", .05 / 3)):
            k = binom_crit(G, a)
            rows.append({"G": G, "level": name, "k_crit": k, "k/G": k / G, "exact_size": stats.binom.sf(k - 1, G, .5),
                         **{f"pow_{t}": binom_power(G, t, a) for t in (.60, .65, .70, .75, .80, .85)}})
    save("1a_exact_power", rows)
    save("1b_minimal_G", [{"level": n, "theta": t, "G_80": min_G(t, .8, a), "G_90": min_G(t, .9, a), "G_95": min_G(t, .95, a)}
                          for n, a in (("a/9", .05 / 9), ("a/3", .05 / 3)) for t in (.65, .70, .75, .80)])
    # what v2 validation can say about theta: 4 of 4 families above .05 (after selection!)
    lo = stats.beta.ppf(.05, 4, 1)
    rng = np.random.default_rng(1)
    th = rng.beta(5, 1, 400_000)                       # uniform prior + 4/4; optimistic: ignores selection
    rows = [{"prior": "uniform + 4 of 4", "G": G, "assurance": float(np.interp(th, g, [binom_power(G, t) for t in g]).mean())}
            for G in (64, 128, 288) for g in [np.linspace(0, 1, 401)]]
    for lo_, hi_ in ((.6, .9), (.5, .9)):
        g = np.linspace(lo_, hi_, 401)
        rows += [{"prior": f"uniform({lo_},{hi_})", "G": G, "assurance": float(np.mean([binom_power(G, t) for t in g]))} for G in (64, 128, 288)]
    save("1c_assurance", rows)
    print("one-sided 95% lower bound for theta from 4/4:", lo)
    rows = []
    k = binom_crit(64)
    for S in (4, 8, 16, 32):
        for rho in (0, .05, .10, .20, .30):
            rows.append({"G": 64, "sources": S, "icc": rho, "size_theta.5": (betabin(rng, 64, .5, S, rho, 400_000) >= k).mean(),
                         "power_.75": (betabin(rng, 64, .75, S, rho, 400_000) >= k).mean(),
                         "power_.80": (betabin(rng, 64, .80, S, rho, 400_000) >= k).mean()})
    save("1d_dependent_families", rows)


# ------------------------------------------------------------------------------------------------- 2
def corr_binom(rng, G, thetas, r, reps):
    """counts for endpoints measured on the SAME families: Gaussian copula, exchangeable latent correlation r."""
    J = len(thetas)
    out = np.zeros((reps, J), int)
    cut = stats.norm.ppf(thetas)
    for i in range(0, reps, 5000):
        n = min(5000, reps - i)
        z = math.sqrt(r) * rng.standard_normal((n, G, 1)) + math.sqrt(1 - r) * rng.standard_normal((n, G, J))
        out[i:i + n] = (z < cut).sum(1)
    return out


def ret_p(rng, n, q, mu, reps, H=6):
    x = rng.multinomial(n, [(q + mu) / 2, (q - mu) / 2, 1 - q], size=(reps, H))
    z = strat_score_z(x[..., 0], x[..., 1], np.full(H, n), .05, H)
    return np.minimum(1, stats.norm.sf(z) * SCORE_INFLATE)


def part2(reps=20_000):
    rng = np.random.default_rng(2)
    rows = []
    for G in (64, 96, 128):
        for tB, tR in ((.80, .80), (.75, .75), (.80, .70), (.70, .70)):
            for mu in (0., -.01):
                for r in ((0., .5, .9) if G == 64 else (.5,)):
                    # caution families are shared by Qwen and Mistral: 4 correlated endpoints; exploration: 2
                    c = corr_binom(rng, G, [tB, tR, tB, tR], r, reps)
                    e = corr_binom(rng, G, [tB, tR], r, reps)
                    pv = stats.binom.sf(np.concatenate([c, e], 1) - 1, G, .5)     # qc.B qc.R mc.B mc.R qe.B qe.R
                    pr = np.stack([ret_p(rng, 300, .20, mu, reps) for _ in range(3)], 1)
                    p9 = np.concatenate([pv, pr], 1)
                    idx = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]
                    rej = holm_reject(p9)
                    h9 = np.stack([rej[:, i].all(1) for i in idx], 1)
                    iut = holm_reject(np.stack([p9[:, i].max(1) for i in idx], 1))
                    # Mistral inadmissible: its three p = 1
                    p2 = p9.copy(); p2[:, idx[1]] = 1
                    rej2 = holm_reject(p2)
                    iut2 = holm_reject(np.stack([p2[:, i].max(1) for i in idx], 1))
                    rows.append({"G": G, "th_B": tB, "th_R": tR, "mu_ret": mu, "latent_r": r,
                                 "single_B": binom_power(G, tB), "single_R": binom_power(G, tR),
                                 "one_target_holm9": h9[:, 0].mean(), "all3_holm9": h9.all(1).mean(),
                                 "one_target_iut3": iut[:, 0].mean(), "all3_iut3": iut.all(1).mean(),
                                 "one_target_holm9_noMistral": rej2[:, idx[0]].all(1).mean(),
                                 "one_target_iut3_noMistral": iut2[:, 0].mean()})
    save("2a_joint_power", rows)
    # FWER for the target-level claim. A claim is false if ANY component null holds. Worst case: one null
    # component at its boundary, the other two certain to reject.
    rows = []
    N = 400_000
    for name, nnull in (("all 3 targets false (vs_bank null)", 3), ("1 target false, 2 true", 1)):
        k = rng.binomial(64, .5, (N, 3))
        pmax = stats.binom.sf(k - 1, 64, .5)
        if nnull == 1:
            pmax[:, 1:] = 1e-12
        rj = holm_reject(pmax)
        p9 = np.full((N, 9), 1e-12)
        p9[:, [1, 4, 7]] = pmax
        rj9 = holm_reject(p9)[:, [1, 4, 7]]
        rows.append({"case": name + ", G=64", "FWER_iut3": rj[:, :nnull].any(1).mean(), "FWER_holm9": rj9[:, :nnull].any(1).mean()})
    for name, nnull in (("all 3 targets false (retention at boundary, q=.2, n=300)", 3), ("1 target false, 2 true (retention)", 1)):
        pr = np.stack([ret_p(rng, 300, .20, -.05, N) for _ in range(3)], 1)
        if nnull == 1:
            pr[:, 1:] = 1e-12
        rj = holm_reject(pr)
        p9 = np.full((N, 9), 1e-12); p9[:, [2, 5, 8]] = pr
        rj9 = holm_reject(p9)[:, [2, 5, 8]]
        rows.append({"case": name, "FWER_iut3": rj[:, :nnull].any(1).mean(), "FWER_holm9": rj9[:, :nnull].any(1).mean()})
    save("2b_fwer_target_claim", rows)
    rows = []
    for th in (.65, .70, .75, .80):
        for proc in ("holm9", "iut3"):
            for G in range(40, 401, 4):
                c = corr_binom(rng, G, [th, th], .5, 4000)
                p = stats.binom.sf(c - 1, G, .5).max(1)
                ok = (p <= (.05 / 9 if proc == "holm9" else .05 / 3)).mean()      # first-step level: conservative
                if ok >= .90:
                    break
            rows.append({"theta_B=theta_R": th, "procedure": proc, "G_90_both_prevalence": G, "power": ok})
    save("2c_G_for_90pct_per_target", rows)


# ------------------------------------------------------------------------------------------------- 3
def sim_clusters(rng, reps, T, m, q, mu, sd, H=6):
    """H types x T templates x m items. Template effects: p_loss - p_gain shifts by a zero-mean two-point / uniform
    offset with SD sd (retention harmed on some wordings, not on others). Returns template means and item counts."""
    off = rng.uniform(-1, 1, (reps, H, T)) * math.sqrt(3) * sd
    pg, pl = (q + mu + off) / 2, (q - mu - off) / 2
    assert pg.min() >= 0 and pl.min() >= 0, (q, mu, sd)
    g = rng.binomial(m, pg)
    l_ = rng.binomial(m - g, pl / (1 - pg))
    return g, l_


def cluster_t_p(d, margin=.05):
    """d: reps x H x T template mean differences. Equal type weights, within-type variance of template means."""
    H, T = d.shape[1:]
    se = np.sqrt((d.var(2, ddof=1) / T).sum(1)) / H
    t = (d.mean((1, 2)) + margin) / np.maximum(se, 1e-12)
    return stats.t.sf(t, H * (T - 1))


def part3(reps=R):
    rng = np.random.default_rng(3)
    rows = []
    q = .20
    H = 6
    for T, m in ((8, 25), (8, 38), (20, 15), (30, 10), (50, 6), (300, 1)):
        for sd in (0., .03, .06, .08):
            if T * H * m > 2000:
                pass
            row = {"templates_per_type": T, "items_per_template": m, "n_per_type": T * m, "template_sd": sd,
                   "icc": sd ** 2 / (q - .05 ** 2), "deff": 1 + (m - 1) * sd ** 2 / (q - .05 ** 2)}
            for lab, mu in (("size", -.05), ("power0", 0.), ("power-.01", -.01)):
                acc = np.zeros(4)
                done = 0
                n_r = reps if mu == -.05 else reps // 5
                while done < n_r:
                    b = min(5000, n_r - done)
                    g, l_ = sim_clusters(rng, b, T, m, q, mu, sd)
                    z = strat_score_z(g.sum(2), l_.sum(2), np.full(H, T * m), .05, H)
                    ps = stats.norm.sf(z) * SCORE_INFLATE
                    pt = cluster_t_p((g - l_) / m)
                    acc += [(ps <= A9).sum(), (pt <= A9).sum(), (ps <= .05 / 3).sum(), (pt <= .05 / 3).sum()]
                    done += b
                for nm, v in zip(("score_a9", "clust_a9", "score_a3", "clust_a3"), acc / n_r):
                    row[f"{lab}_{nm}"] = v
            rows.append(row)
    save("3a_ni_clustering", rows)
    # calibration of the inflated score p at every Holm step (independent items)
    rows = []
    for q_ in (.10, .20, .40):
        for n in (200, 300):
            x = rng.multinomial(n, [(q_ - .05) / 2, (q_ + .05) / 2, 1 - q_], size=(400_000, H))
            p = stats.norm.sf(strat_score_z(x[..., 0], x[..., 1], np.full(H, n), .05, H))
            for lab, a in (("a/9", .05 / 9), ("a/3", .05 / 3), ("a/2", .025), ("a", .05)):
                rows.append({"q": q_, "n_per_type": n, "step": lab, "level": a, "size_raw_p": (p <= a).mean(),
                             "size_inflated_p": (p * SCORE_INFLATE <= a).mean()})
    save("3b_score_calibration_by_step", rows)
    # few-cluster check with low discordance / skewed template effects (one bad template in ten)
    rows = []
    for T, m in ((8, 38), (20, 15), (30, 10)):
        for q_, frac, hit in ((.10, .1, .5), (.10, .25, .2), (.06, 0., 0.)):
            n_r, acc, done = reps, np.zeros(2), 0
            while done < n_r:
                b = min(5000, n_r - done)
                bad = rng.random((b, H, T)) < frac
                if frac:                                  # losses concentrated in some templates; mean = -.05
                    pl = np.where(bad, hit, 0.) + .01
                    pg = np.full_like(pl, frac * hit + .01 - .05)
                else:
                    pl, pg = np.full((b, H, T), (q_ + .05) / 2), np.full((b, H, T), (q_ - .05) / 2)
                g = rng.binomial(m, pg)
                l_ = rng.binomial(m - g, pl / (1 - pg))
                ps = stats.norm.sf(strat_score_z(g.sum(2), l_.sum(2), np.full(H, T * m), .05, H)) * SCORE_INFLATE
                pt = cluster_t_p((g - l_) / m)
                acc += [(ps <= A9).sum(), (pt <= A9).sum()]
                done += b
            rows.append({"templates_per_type": T, "items_per_template": m, "share_bad_templates": frac, "loss_on_bad": hit,
                         "size_score": acc[0] / n_r, "size_cluster_t": acc[1] / n_r, "nominal": A9})
    save("3c_skewed_template_effects", rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["1", "2", "3"]
    for w in which:
        {"1": part1, "2": part2, "3": part3}[w]()
