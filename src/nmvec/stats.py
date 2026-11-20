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
