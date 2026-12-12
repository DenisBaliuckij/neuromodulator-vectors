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
