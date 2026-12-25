"""Tiny, dependency-free significance helpers.

The graded pool exists to give the experiment statistical power (n >= 15), so
the results need a p-value. The repo's container ships only torch + transformers
(no scipy), so these implement the exact binomial sign test by hand.
"""
from __future__ import annotations

import math


def two_sided_binom_p(k: int, n: int, p: float = 0.5) -> float:
    """Two-sided exact binomial p-value for k successes in n trials under H0: p.

    The two-sided p is the total probability of outcomes no more likely than the
    observed one (for p=0.5 this is symmetric about n/2)."""
    if n <= 0:
        return 1.0

    def pmf(j: int) -> float:
        return math.comb(n, j) * p ** j * (1 - p) ** (n - j)

    obs = pmf(k)
    # Include every outcome at least as extreme (as unlikely) as the observed one.
    # The tolerance MUST be relative to `obs`: an absolute slack (e.g. `obs + 1e-12`)
    # is catastrophic when obs is tiny — it then admits the whole sub-1e-12 tail and
    # floors any genuinely significant result to ~1e-12 regardless of its true value.
    total = sum(pmf(j) for j in range(n + 1) if pmf(j) <= obs * (1 + 1e-9))
    return min(1.0, total)


def sign_test(diffs, tol: float = 0.0) -> tuple[int, int, float]:
    """Sign test over paired differences.

    Returns (wins, trials, p): `trials` non-tie diffs, `wins` of them positive,
    and the two-sided exact binomial p against a 50/50 null. Ties (|d| <= tol)
    are dropped, as the sign test requires."""
    nonzero = [d for d in diffs if abs(d) > tol]
    trials = len(nonzero)
    wins = sum(1 for d in nonzero if d > 0)
    return wins, trials, two_sided_binom_p(wins, trials)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


# --- v2: scenario-level inference (dependency-free) ---------------------------
import random as _random


def mcnemar(base, steered) -> tuple[int, int, float]:
    """Exact McNemar on paired 0/1 indicators (ties = equal pairs or 0.5s dropped)."""
    gained = sum(1 for b, s in zip(base, steered) if s == 1 and b == 0)
    lost = sum(1 for b, s in zip(base, steered) if s == 0 and b == 1)
    return gained, lost, two_sided_binom_p(gained, gained + lost)


def signflip_p(diffs, alternative: str = "greater", n_perm: int = 200_000, seed: int = 0) -> float:
    """Paired sign-flip permutation test on the mean of per-unit differences.

    Exact enumeration when 2^n <= n_perm, otherwise Monte Carlo with a fixed
    seed (p = (1 + #extreme) / (1 + n_perm), never 0). alternative: 'greater'
    (H1: mean > 0), 'less' or 'two-sided'."""
    d = [float(x) for x in diffs]
    n = len(d)
    if n == 0:
        return 1.0
    obs = sum(d) / n

    def extreme(m: float) -> bool:
        eps = 1e-12 * max(1.0, abs(obs))
        if alternative == "greater":
            return m >= obs - eps
        if alternative == "less":
            return m <= obs + eps
        return abs(m) >= abs(obs) - eps

    if 2 ** n <= n_perm:
        cnt = 0
        for mask in range(2 ** n):
            s = sum(-x if (mask >> i) & 1 else x for i, x in enumerate(d))
            cnt += extreme(s / n)
        return cnt / 2 ** n
    rng = _random.Random(seed)
    cnt = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        cnt += extreme(s / n)
    return (1 + cnt) / (1 + n_perm)


def bootstrap_ci(xs, level: float = 0.95, n_boot: int = 20_000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling units (scenarios)."""
    x = [float(v) for v in xs]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    rng = _random.Random(seed)
    means = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return lo, hi


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down over a named family. Returns adjusted p and
    reject flag per hypothesis (adjusted p is monotone, capped at 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    running = 0.0
    still = True
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rej = still and p <= alpha / (m - i)
        if not rej:
            still = False
        out[k] = {"p": p, "p_holm": adj, "reject": rej}
    return out


# --- v2.1: distribution-robust confirmatory inference (dependency-free) -------
# Audit 16.12 E01/E02/E20/E04: the v2 sign-flip on scenario means is not a valid test of a mean without
# symmetry, scenarios are not independent units, Holm's m must be the fixed list of 9 hypotheses, and the
# sign-flip on d + .05 for {-1,0,1} differences has exact size 3.88 % instead of .556 % at n = 160
# (experiments/v21_power.py section C). Replacements:
#   * prevalence: exact one-sided binomial on the count of independent families with D_g > SESOI
#   * retention NI: stratified restricted-score (Tango 1998) test, equal type weights (proposed primary),
#     and the audit draft's stratified Clopper-Pearson union bound (implemented, reported, conservative)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Bin(n, p), exact (log-space terms, fsum)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
             for j in range(k, n + 1)]
    return min(1.0, math.fsum(terms))


def prevalence_test(family_effects, sesoi: float, p0: float = 0.5) -> dict:
    """H0: Pr(D_g > sesoi) <= p0 vs >. Ties (D_g == sesoi) and NaN count as failures (never dropped)."""
    d = [float(x) for x in family_effects]
    k = sum(1 for x in d if x == x and x > sesoi)
    return {"k": k, "G": len(d), "p": binom_sf(k, len(d), p0) if d else 1.0, "sesoi": sesoi, "p0": p0}


def _betacf(a, b, x, itmax=400, eps=3e-16):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_lower(k: int, n: int, a: float) -> float:
    return 0.0 if k == 0 else beta_ppf(a, k, n - k + 1)


def cp_upper(k: int, n: int, a: float) -> float:
    return 1.0 if k == n else beta_ppf(1 - a, k + 1, n - k)


def cp_union_bound(gains, losses, ns, alpha: float) -> float:
    """audit-draft lower bound for mu = mean_h (p_gain,h - p_loss,h): union bound over 2H one-sided
    Clopper-Pearson limits at alpha / (2H) each. Pr(L <= mu) >= 1 - alpha for independent pairs."""
    H = len(ns)
    a = alpha / (2 * H)
    return sum(cp_lower(g, n, a) - cp_upper(l, n, a) for g, l, n in zip(gains, losses, ns)) / H


def cp_union_ni_p(gains, losses, ns, margin: float = 0.05, floor: float = 1e-15) -> float:
    """p_NI = inf{alpha : L(alpha) > -margin}; L is increasing in alpha -> bisection on log alpha."""
    if cp_union_bound(gains, losses, ns, 1.0 - 1e-12) <= -margin:
        return 1.0
    if cp_union_bound(gains, losses, ns, floor) > -margin:
        return floor
    lo, hi = math.log(floor), math.log(1.0 - 1e-12)
    for _ in range(80):
        mid = (lo + hi) / 2
        if cp_union_bound(gains, losses, ns, math.exp(mid)) > -margin:
            hi = mid
        else:
            lo = mid
    return math.exp(hi)


def tango_restricted_var(gain: int, loss: int, n: int, delta: float) -> float:
    """Var(d_hat), d = p_gain - p_loss, at the restricted MLE under H0 d = delta (Tango 1998).
    With p_loss = x: 2n x^2 - [(b+c) + (c-b) delta - 2n delta] x - b delta (1-delta) = 0 (b = losses,
    c = gains); feasible root; Var = (p_gain + p_loss - delta^2) / n."""
    b, c = float(loss), float(gain)
    B = (b + c) + (c - b) * delta - 2 * n * delta
    x = (B + math.sqrt(max(B * B + 8 * n * b * delta * (1 - delta), 0.0))) / (4 * n)
    x = min(max(x, max(0.0, -delta)), (1 - delta) / 2)
    return (2 * x + delta - delta * delta) / n


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def stratified_score_ni(gains, losses, ns, margin: float = 0.05) -> dict:
    """Equal-weight stratified restricted-score NI test for mu = mean_h (p_gain,h - p_loss,h) > -margin.
    Independent paired units within strata required. Size checked by simulation (v21_power.py D)."""
    H = len(ns)
    mu = sum((g - l) / n for g, l, n in zip(gains, losses, ns)) / H
    var = sum(tango_restricted_var(g, l, n, -margin) for g, l, n in zip(gains, losses, ns)) / H ** 2
    z = (mu + margin) / math.sqrt(var) if var > 0 else (float("inf") if mu > -margin else float("-inf"))
    return {"estimate": mu, "z": z, "p": _norm_sf(z), "margin": -margin, "strata": H}


# The normal-approximation score p is slightly liberal: its largest simulated size at nominal .05/9 is .00562, and
# .005 is the level at which it stays below .05/9 (v21_power.py D). Holm compares p with .05/m, .05/(m-1), ..., so
# the calibration has to be carried by the p-value itself, not by one threshold.
SCORE_NI_CALIBRATION = (0.05 / 9) / 0.005


def calibrated_score_p(p: float) -> float:
    """score-test p on the scale that Holm may use: raw p <= .005 <=> calibrated p <= .05/9."""
    return min(1.0, p * SCORE_NI_CALIBRATION)


def cluster_betting_ni(clusters_by_type: dict[str, list[float]], margin: float = 0.05, bet: float = 0.9) -> dict:
    """NI test on independent cluster means, valid in finite samples for ANY distribution of the means.

    X_hj in [-1, 1] = mean over the items of cluster j (question template, or source if templates share one) of
    strict_real - strict_base; mu_h = E X_hj for task type h. H0: mean_h mu_h <= -margin.
      E = prod_hj (1 + bet * (X_hj + margin)),  0 < bet < 1 / (1 - margin) fixed in advance,  p = min(1, 1 / E).
    Under H0, with J independent clusters in each of H types, E[E] = prod_h (1 + bet (mu_h + margin))^J
    <= (1 + bet * (mean_h mu_h + margin))^(HJ) <= 1 (AM-GM), so P(p <= a) <= a for every a (Markov). Rare, skewed
    and type-specific losses are covered; dependence of items inside a cluster is arbitrary.
    The guarantee is CONDITIONAL on: (1) independent clusters, i.e. one independent source per cluster -- with templates
    sharing a source the size does not shrink as templates are added (experiments/v21_dependence_checks.py dep_ni);
    (2) bet, type weights, sample and handling of missing answers fixed before the data; (3) one analysis of the full
    sample: with unequal type means the running product is not a supermartingale, so no stopping between types.
    Equal cluster numbers per type are required by the proof -> fail closed. The product is computed as a sum of logs
    (fsum: order-independent); p is capped before exponentiation, so it cannot overflow."""
    if not 0.0 < bet < 1.0 / (1.0 - margin):
        raise ValueError(f"bet must lie in (0, {1.0 / (1.0 - margin):.4f})")
    sizes = {len(v) for v in clusters_by_type.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"equal, non-zero cluster numbers per type required, got {sorted(sizes)}")
    x = [float(v) for vs in clusters_by_type.values() for v in vs]
    if any(not (-1.0 - 1e-12 <= v <= 1.0 + 1e-12) for v in x):          # NaN fails too
        raise ValueError("cluster means must be finite and lie in [-1, 1]")
    log_e = math.fsum(math.log1p(bet * (v + margin)) for v in x)
    return {"estimate": sum(x) / len(x), "log_e": log_e, "p": math.exp(min(0.0, -log_e)), "margin": -margin,
            "bet": bet, "types": len(clusters_by_type), "clusters_per_type": sizes.pop()}


def holm_fixed(pvals: dict[str, float], ids: list[str], alpha: float = 0.05) -> dict[str, dict]:
    """Holm over a FIXED list of hypothesis ids: a missing / inadmissible / NaN p is set to 1 (m never shrinks)."""
    full = {}
    for i in ids:
        p = pvals.get(i)
        full[i] = 1.0 if (p is None or p != p) else float(p)
    extra = set(pvals) - set(ids)
    if extra:
        raise ValueError(f"p-values for hypotheses outside the registered family: {sorted(extra)}")
    return holm(full, alpha)
