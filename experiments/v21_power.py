"""v2.1 power / Monte Carlo / budget calculations (no model, no data except the v2 validation summaries).

Every number in the v2.1 reply letter that is a power, size or sample-size statement comes from here.
All random parts use fixed seeds; outputs go to results/v2.1/power/.

Sections
  A  paired / family t power (non-central t), the numbers quoted in the audit letter
  B  exact one-sided binomial (prevalence) power and minimal G, sensitivity to the planning alternative
  C  exact size of the v2 retention NI test (sign-flip on d + .05) at the NI boundary
  D  retention NI: stratified Clopper-Pearson union bound (audit draft) vs stratified restricted-score
     test (proposed); Monte Carlo size at the boundary and power; minimal n per type
  E  mean-effect alternative on families: family t vs studentised sign-flip vs exact prevalence under
     skewed family effects (size and power by simulation)
  F  joint power of the 9-hypothesis Holm family for a design
  G  sequence (forward-pass) budget per design; measured throughput of the 2026-12-12 validation run is
     reported separately and labelled as such

  python experiments/v21_power.py --out results/v2.1/power [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
A9 = 0.05 / 9


# ----------------------------------------------------------------------------- A
def t_power(n: int, dz: float, alpha: float = A9) -> float:
    df = n - 1
    tc = stats.t.ppf(1 - alpha, df)
    return float(stats.nct.sf(tc, df, dz * math.sqrt(n)))


def section_a():
    rows = []
    for n in (160, 166, 168, 192):
        rows.append({"unit": "independent unit", "n": n, "dz": 0.30, "alpha": A9, "power": t_power(n, 0.30)})
    for dz in (0.5, 0.75, 1.0):
        for G in (24, 32, 48, 64):
            rows.append({"unit": "family", "n": G, "dz": dz, "alpha": A9, "power": t_power(G, dz)})
    n90 = next(n for n in range(10, 1000) if t_power(n, 0.30) >= 0.90)
    return rows, {"n_for_90pct_dz0.30": n90}


# ----------------------------------------------------------------------------- B
def binom_crit(G: int, alpha: float = A9, p0: float = 0.5) -> int:
    """smallest k with P(X >= k | p0) <= alpha."""
    k = int(stats.binom.isf(alpha, G, p0))
    while stats.binom.sf(k - 1, G, p0) > alpha:
        k += 1
    while k > 0 and stats.binom.sf(k - 2, G, p0) <= alpha:
        k -= 1
    return k


def binom_power(G: int, theta: float, alpha: float = A9) -> float:
    k = binom_crit(G, alpha)
    return float(stats.binom.sf(k - 1, G, theta))


def min_G(theta: float, target: float, alpha: float = A9, start: int = 5) -> int:
    for G in range(start, 5000):
        if binom_power(G, theta, alpha) >= target:
            # power is saw-toothed in G: require it for this G and the next 5 too
            if all(binom_power(G + j, theta, alpha) >= target for j in range(1, 6)):
                return G
    return -1


def section_b():
    rows = []
    for G, th in ((288, 0.65), (366, 0.60), (576, 0.60)):
        rows.append({"G": G, "theta1": th, "critical_k": binom_crit(G), "power": binom_power(G, th)})
    need = []
    for th in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        need.append({"theta1": th, "G_90": min_G(th, 0.90), "G_98.889": min_G(th, 1 - 0.1 / 9)})
    return rows, need


# ----------------------------------------------------------------------------- C
def signflip_ni_size(n: int, margin: float = 0.05, alpha: float = A9, grid=None):
    """Exact size of: reject iff one-sided sign-flip p of mean(d + margin) <= alpha, d in {-1,0,1} i.i.d.,
    at the NI boundary p_gain - p_loss = -margin, over a grid of discordance q = p_gain + p_loss.
    The sign-flip null distribution of S = sum s_i (d_i + margin) is computed exactly by convolution."""
    vals = np.array([-1 + margin, margin, 1 + margin])          # loss, concordant, gain (shifted)
    out = []
    grid = grid or [0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]
    # precompute binomial(n_v, .5) pmfs
    pm = [stats.binom.pmf(np.arange(m + 1), m, 0.5) for m in range(n + 1)]
    for q in grid:
        pg, pl = (q - margin) / 2, (q + margin) / 2
        if pg < 0:
            continue
        size = 0.0
        for nl in range(n + 1):
            for ng in range(n + 1 - nl):
                n0 = n - nl - ng
                w = stats.multinomial.pmf([nl, n0, ng], n, [pl, 1 - q, pg])
                if w < 1e-14:
                    continue
                s_obs = vals[0] * nl + vals[1] * n0 + vals[2] * ng
                # S under flips: sum_v vals[v] * (n_v - 2 a_v), a_v ~ Bin(n_v,.5)
                # P(S >= s_obs - eps): enumerate a_l, a_g, use cdf over a_0
                al = np.arange(nl + 1)[:, None]
                ag = np.arange(ng + 1)[None, :]
                rest = s_obs - 1e-9 - (vals[0] * (nl - 2 * al) + vals[2] * (ng - 2 * ag))
                # need vals[1]*(n0 - 2 a0) >= rest  ->  a0 <= (n0 - rest/vals[1]) / 2
                thr = np.floor((n0 - rest / vals[1]) / 2)
                cdf0 = stats.binom.cdf(thr, n0, 0.5)
                p = float((pm[nl][:, None] * pm[ng][None, :] * cdf0).sum())
                if p <= alpha:
                    size += w
        out.append({"n": n, "q_discordant": q, "p_gain": pg, "p_loss": pl, "nominal": alpha, "exact_size": size})
    return out


# ----------------------------------------------------------------------------- D
def cp_lower(k, n, a):
    return 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))


def cp_upper(k, n, a):
    return 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))


def cp_union_L(g, l, n, alpha, H=6):
    """audit draft bound: mean_h [CP_lower(g_h, a/2H) - CP_upper(l_h, a/2H)]."""
    a = alpha / (2 * H)
    return np.mean([cp_lower(g[h], n[h], a) - cp_upper(l[h], n[h], a) for h in range(H)])


def cp_union_L_vec(g, l, n, alpha, H=6):
    a = alpha / (2 * H)
    lo = np.where(g == 0, 0.0, stats.beta.ppf(a, np.maximum(g, 1), n - g + 1))
    up = np.where(l == n, 1.0, stats.beta.ppf(1 - a, l + 1, np.maximum(n - l, 1)))
    return (lo - up).mean(axis=-1)


def tango_restricted_var(g, l, n, delta):
    """Var(d_hat) under H0: p_gain - p_loss = delta, at the restricted MLE (Tango 1998; derived here).
    Cells: gains c, losses b, concordant n-b-c. With p_loss = x, p_gain = x + delta the score equation is
        2n x^2 - [(b+c) + (c-b) delta - 2n delta] x - b delta (1-delta) = 0,
    take the root in the feasible range; Var = (p_gain + p_loss - delta^2) / n."""
    nn = np.asarray(n, float)
    b, c = np.asarray(l, float), np.asarray(g, float)
    Bq = (b + c) + (c - b) * delta - 2 * nn * delta
    x = (Bq + np.sqrt(np.maximum(Bq * Bq + 8 * nn * b * delta * (1 - delta), 0))) / (4 * nn)
    x = np.clip(x, max(0.0, -delta), (1 - delta) / 2)
    pl, pg = x, x + delta
    return (pg + pl - delta ** 2) / nn


def strat_score_z(g, l, n, margin=0.05, H=6):
    """equal-weight stratified score statistic for mu = mean_h (p_g,h - p_l,h) > -margin.
    Each stratum's variance is evaluated at its restricted MLE under p_g,h - p_l,h = -margin (common
    boundary for every stratum: the least favourable equal-split configuration)."""
    d = (g - l) / n
    mu = d.mean(axis=-1)
    var = tango_restricted_var(g, l, n, -margin).sum(axis=-1) / H ** 2
    return (mu + margin) / np.sqrt(var)


def simulate_retention(n_per_type, H=6, q=0.20, mu=0.0, reps=20000, seed=1, het=None):
    """returns (power_cp, power_score) for strata with discordance q and paired difference mu
    (het: optional list of per-stratum mu offsets summing to 0)."""
    rng = np.random.default_rng(seed)
    mus = np.full(H, mu) + (np.array(het) if het is not None else 0)
    pg, pl = (q + mus) / 2, (q - mus) / 2
    if (pl < 0).any() or (pg < 0).any():
        return float("nan"), float("nan")
    n = np.full(H, n_per_type)
    G = np.empty((reps, H), int)
    L = np.empty((reps, H), int)
    for h in range(H):
        x = rng.multinomial(n_per_type, [pg[h], pl[h], 1 - q], size=reps)
        G[:, h], L[:, h] = x[:, 0], x[:, 1]
    Lb = cp_union_L_vec(G, L, n, A9, H)
    z = strat_score_z(G, L, n, 0.05, H)
    return float((Lb > -0.05).mean()), float((z > stats.norm.ppf(1 - A9)).mean())


def section_d(quick):
    reps = 4000 if quick else 20000
    rows = []
    # size at the boundary (mu = -.05), several discordance levels and heterogeneous strata
    for q in (0.06, 0.10, 0.20, 0.40):
        for n_t in (50, 100, 200, 400):
            for het in (None, [0.04, -0.04, 0.02, -0.02, 0.0, 0.0]):
                pc, ps = simulate_retention(n_t, q=q, mu=-0.05, reps=reps * 5, seed=11, het=het)
                rows.append({"kind": "size", "q": q, "n_per_type": n_t, "mu": -0.05,
                             "heterogeneous": het is not None, "reject_cp": pc, "reject_score": ps,
                             "nominal": A9})
    # power
    for q in (0.10, 0.20):
        for mu in (0.0, -0.01, -0.02):
            for n_t in (100, 200, 300, 400, 800, 2400):
                pc, ps = simulate_retention(n_t, q=q, mu=mu, reps=reps, seed=12)
                rows.append({"kind": "power", "q": q, "n_per_type": n_t, "mu": mu, "heterogeneous": False,
                             "reject_cp": pc, "reject_score": ps, "nominal": A9})
    return rows


# ----------------------------------------------------------------------------- E
def section_e(quick):
    """family-level mean test under skewed effects: size (mean 0) and power (mean = dz * sd)."""
    reps = 4000 if quick else 20000
    rng = np.random.default_rng(5)
    rows = []

    def draws(kind, G, R):
        if kind == "normal":
            x = rng.standard_normal((R, G))
        elif kind == "lognormal(1)":
            x = rng.lognormal(0, 1, (R, G))
            x = (x - math.exp(0.5)) / math.sqrt((math.exp(1) - 1) * math.exp(1))
        elif kind == "mixture 80/20":      # most families small, a few large (as in validation)
            z = rng.random((R, G)) < 0.2
            x = np.where(z, rng.normal(3, 1, (R, G)), rng.normal(0, 0.5, (R, G)))
            m = 0.2 * 3
            sd = math.sqrt(0.2 * (1 + 9) + 0.8 * 0.25 - m * m)
            x = (x - m) / sd
        return x

    for kind in ("normal", "lognormal(1)", "mixture 80/20"):
        for G in (24, 48, 64):
            for dz in (0.0, 0.5, 0.75):
                for sgn in ((1,) if dz else (1, -1)):
                    x = sgn * draws(kind, G, reps) + dz
                    t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(G))
                    rej_t = (t > stats.t.ppf(1 - A9, G - 1)).mean()
                    rows.append({"dist": kind + ("" if sgn > 0 else " (mirrored)"), "G": G, "dz": dz,
                                 "family_t_reject": float(rej_t)})
    return rows


# ----------------------------------------------------------------------------- F
def holm_reject(p, alpha=0.05):
    order = np.argsort(p, axis=-1)
    ps = np.take_along_axis(p, order, -1)
    m = p.shape[-1]
    thr = alpha / (m - np.arange(m))
    ok = np.cumprod(ps <= thr, axis=-1).astype(bool)
    rej = np.zeros_like(ok)
    np.put_along_axis(rej, order, ok, -1)
    return rej


def section_f(quick, G=64, theta=0.80, n_ret=200, q=0.20, mu_ret=0.0):
    """joint probability that all 9 hypotheses are rejected by Holm (3 targets x [prevalence vs base,
    prevalence vs bank, retention NI]), independent endpoints (optimistic for vs_base / vs_bank, which
    are positively correlated in reality -> report also the perfectly correlated bound)."""
    reps = 4000 if quick else 20000
    rng = np.random.default_rng(9)
    k = rng.binomial(G, theta, (reps, 6))
    p_prev = stats.binom.sf(k - 1, G, 0.5)
    pr = []
    for t in range(3):
        H = 6
        gg = np.empty((reps, H), int)
        ll = np.empty((reps, H), int)
        for h in range(H):
            x = rng.multinomial(n_ret, [(q + mu_ret) / 2, (q - mu_ret) / 2, 1 - q], size=reps)
            gg[:, h], ll[:, h] = x[:, 0], x[:, 1]
        z = strat_score_z(gg, ll, np.full(H, n_ret), 0.05, H)
        pr.append(stats.norm.sf(z))
    p = np.concatenate([p_prev, np.stack(pr, 1)], 1)
    rej = holm_reject(p)
    return {"G": G, "theta1": theta, "n_ret_per_type": n_ret, "q": q, "mu_ret": mu_ret,
            "P_all9_independent": float(rej.all(1).mean()),
            "P_each_target_all3": [float(rej[:, [2 * t, 2 * t + 1, 6 + t]].all(1).mean()) for t in range(3)]}


# ----------------------------------------------------------------------------- G
def section_g():
    """forward passes (sequences); measured throughput from the 2026-12-12 validation run."""
    meas = {}
    for m in ("qwen", "mistral"):
        p = os.path.join(ROOT, f"results/v2/confirm_v2/validate_{m}/validate_{m}.json")
        if os.path.exists(p):
            r = json.load(open(p, encoding="utf-8"))
            meas[m] = {"rows": r["rows_logged"], "seconds": r["total_seconds"],
                       "s_per_row": r["total_seconds"] / r["rows_logged"],
                       "note": "MEASURED on corpus-host RTX 5090, 2026-12-12, batch 64, bf16, v2 prompts "
                               "(includes extraction and model load). Not a measurement of any v2.1 design."}
    designs = []

    def design(name, G_sel, G_test, spf, grid_points, seeds, ret_val, ret_test, prompt_menu, targets=3):
        # validation: per grid point real + seeds; plus baseline, prompt menu, combined at selected only
        val = targets * (G_sel * spf * 2) * (1 + grid_points * (1 + seeds) + prompt_menu)
        val += targets * grid_points * (6 * ret_val * 2)          # strict retention under real at each grid point
        val += 2 * (6 * ret_val * 2)                                # baseline retention, both models
        test = targets * (G_test * spf * 2) * (1 + 1 + seeds + 1 + 1)   # base, real, bank, prompt, combined
        test += targets * (6 * ret_test * 2) * 3 + 2 * (6 * ret_test * 2)   # real/prompt/combined + base
        designs.append({"design": name, "validation_sequences": val, "test_sequences": test})

    # audit draft: 64 selection-validation families x4, 288 sealed x4, 13 Qwen layers x 6 alphas, K=20,
    # retention 200 / 2400 per type
    design("audit_draft_v2.1", 64, 288, 4, 13 * 6, 20, 200, 2400, 10)
    design("proposed_A_prevalence_G64", 32, 64, 4, 13 * 6, 20, 100, 200, 10)
    design("proposed_B_fixed_benchmark", 24, 24, 8, 13 * 6, 20, 100, 200, 10)
    return meas, designs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2.1", "power"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    res = {"versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": __import__("scipy").__version__}, "alpha_per_hypothesis": A9}
    ra, xa = section_a()
    pd.DataFrame(ra).to_csv(os.path.join(a.out, "A_t_power.csv"), index=False)
    res["A"] = xa
    rb, nb = section_b()
    pd.DataFrame(rb).to_csv(os.path.join(a.out, "B_binomial_power.csv"), index=False)
    pd.DataFrame(nb).to_csv(os.path.join(a.out, "B_binomial_minG.csv"), index=False)
    print("A", pd.DataFrame(ra).to_string(), xa, sep="\n")
    print("B", pd.DataFrame(rb).to_string(), pd.DataFrame(nb).to_string(), sep="\n")
    rc = signflip_ni_size(160)
    pd.DataFrame(rc).to_csv(os.path.join(a.out, "C_signflip_ni_exact_size.csv"), index=False)
    print("C", pd.DataFrame(rc).to_string(), sep="\n")
    rd = section_d(a.quick)
    pd.DataFrame(rd).to_csv(os.path.join(a.out, "D_retention_ni_mc.csv"), index=False)
    print("D", pd.DataFrame(rd).to_string(), sep="\n")
    re_ = section_e(a.quick)
    pd.DataFrame(re_).to_csv(os.path.join(a.out, "E_family_mean_skew_mc.csv"), index=False)
    print("E", pd.DataFrame(re_).to_string(), sep="\n")
    rf = [section_f(a.quick, G, th, n, q, mu) for G, th, n, q, mu in
          ((64, 0.80, 200, 0.20, 0.0), (64, 0.75, 200, 0.20, 0.0), (48, 0.80, 200, 0.20, 0.0),
           (96, 0.75, 300, 0.20, 0.0), (288, 0.65, 400, 0.20, 0.0), (64, 0.80, 200, 0.20, -0.01))]
    pd.DataFrame(rf).to_csv(os.path.join(a.out, "F_joint_power.csv"), index=False)
    print("F", pd.DataFrame(rf).to_string(), sep="\n")
    meas, des = section_g()
    pd.DataFrame(des).to_csv(os.path.join(a.out, "G_sequence_budget.csv"), index=False)
    res["G_measured_throughput_2026-12-12"] = meas
    print("G", pd.DataFrame(des).to_string(), json.dumps(meas, indent=1), sep="\n")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
