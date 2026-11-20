"""Dependency-free significance helpers behave as specified."""
import math
from fractions import Fraction

from nmvec.stats import mean, sign_test, two_sided_binom_p


def _exact_two_sided(k: int, n: int) -> float:
    """Independent oracle for H0: p=0.5. Since pmf(j) is proportional to C(n,j),
    the two-sided region {j : pmf(j) <= pmf(k)} equals {j : C(n,j) <= C(n,k)} —
    an exact integer comparison with no floating-point tolerance at all."""
    obs = math.comb(n, k)
    tail = sum(math.comb(n, j) for j in range(n + 1) if math.comb(n, j) <= obs)
    return float(Fraction(tail, 2 ** n))


def test_two_sided_binom_all_successes():
    # 8/8 one-directional outcomes: two-sided p = 2 * 0.5**8
    assert abs(two_sided_binom_p(8, 8) - 2 * 0.5 ** 8) < 1e-9


def test_two_sided_binom_tiny_values_not_floored():
    # Regression for the absolute-tolerance bug: outcomes with a true p far below
    # ~1e-12 were silently floored to ~1e-12 (summing the whole sub-1e-12 tail).
    # These three are the manuscript's disputed numbers.
    for k, n, approx in [(141, 162, 5.08e-23), (48, 48, 7.11e-15), (156, 160, 3.69e-41)]:
        ref = _exact_two_sided(k, n)
        got = two_sided_binom_p(k, n)
        assert ref < 1e-13                                   # genuinely tiny
        assert abs(got - ref) <= ref * 1e-6                  # matches the exact oracle
        assert abs(got - approx) <= approx * 0.02            # matches the reported corrected value


def test_two_sided_binom_48_48_closed_form():
    # 48/48: closed form is exactly 2 * 0.5**48 (both all-success tails)
    assert two_sided_binom_p(48, 48) == 2 * 0.5 ** 48


def test_two_sided_binom_even_split_is_one():
    # a perfectly even split is the least surprising outcome
    assert abs(two_sided_binom_p(5, 10) - 1.0) < 1e-9


def test_two_sided_binom_symmetric():
    assert abs(two_sided_binom_p(2, 10) - two_sided_binom_p(8, 10)) < 1e-12


def test_two_sided_binom_never_exceeds_one():
    for n in range(1, 20):
        for k in range(n + 1):
            assert 0.0 <= two_sided_binom_p(k, n) <= 1.0 + 1e-12


def test_sign_test_counts_predicted_direction():
    # five paired diffs, four in the predicted (positive) direction, one tie
    diffs = [0.2, 0.1, 0.05, -0.1, 0.0]
    wins, trials, p = sign_test(diffs)
    assert (wins, trials) == (3, 4)          # ties dropped, 3 of 4 positive
    assert abs(p - two_sided_binom_p(3, 4)) < 1e-12


def test_mean_matches_reference():
    xs = [1.0, 2.0, 3.0, 4.0]
    assert abs(mean(xs) - 2.5) < 1e-12
    assert math.isnan(mean([]))
