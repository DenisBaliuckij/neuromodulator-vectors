"""Options note: exact claims are recomputed; Monte Carlo claims are checked against the saved tables."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import v21_options as O                                                 # noqa: E402


def saved(n):
    return pd.read_csv(os.path.join(O.DT.OUT, n + ".csv"))


def test_one_curator_supports_only_the_claim_about_its_own_procedure():
    d = saved("a_curator_claims").query("G == 96").set_index("theta_spread")
    assert (d.size_claim_about_this_procedure <= O.A3).all()
    assert d.size_claim_about_an_average_curator[.10] == pytest.approx(
        (stats.binom.sf(58, 96, .6) + stats.binom.sf(58, 96, .4)) / 2, rel=1e-4)


def test_minimum_curators_and_bank():
    assert .5 ** 6 <= 1 / 60 < .5 ** 5
    k = saved("c_random_bank_rank_test").set_index("level").minimum_K
    assert k["a/3, three targets"] == 59 and 1 / 21 > O.A3


@pytest.mark.parametrize("lab", list(O.SC))
def test_null_scenarios_lose_exactly_five_points(lab):
    pg, pl = O.SC[lab](5)
    assert (pg - pl).mean() == pytest.approx(-.05) and np.all(pg + pl <= 1)


def test_score_size_stays_below_nominal_in_saved_scenarios():
    d = saved("b_fixed_templates_size")
    assert len(d) == 16 and (d.score_a3 + 3 * d.mc_se_a3 <= O.A3).all() and math.isclose(O.A3, 1 / 60)
