"""Regression tests for the 25.12.2026 design revision (DRAFT). Pure functions, no model, no data, no test items."""
import itertools
import math
import random

import pytest

from nmvec import confirm21 as C21
from nmvec.stats import calibrated_score_p, cluster_betting_ni, stratified_score_ni

TYPES = C21.RETENTION_TYPES
A9 = 0.05 / 9


def _counts(gains, losses, n=300):
    return {t: {"n": n, "gains": gains // 6 + (i < gains % 6), "losses": losses // 6 + (i < losses % 6)}
            for i, t in enumerate(TYPES)}


def _target(name, counts, ni_method="fixed_benchmark_score", clusters=None):
    fam = {f"g{i}": 0.5 for i in range(96)}
    lo = {g: 0.1 for g in fam}
    return C21.target_tests(name, fam, lo, lo, counts, True, ni_method=ni_method, ret_clusters=clusters)


# ---- the bug: DRAFT 79a1b04 / befbc35 handed the UNCALIBRATED score p to Holm although the protocol says .005
def _borderline():
    """counts whose raw score p lies between .005 and .05/9: the old code rejected at the first Holm step."""
    for L, G in itertools.product(range(150, 300), range(100, 250)):
        c = _counts(G, L)
        p = stratified_score_ni([v["gains"] for v in c.values()], [v["losses"] for v in c.values()], [300] * 6)["p"]
        if 0.0051 < p < 0.0055:
            return c, p
    raise AssertionError("no borderline table found")


def test_holm_receives_the_calibrated_ni_p():
    c, raw = _borderline()
    assert raw <= A9 < calibrated_score_p(raw)                       # the two versions decide differently here
    t = _target("qwen:caution", c)
    p = t["qwen:caution.retention_noninferior"]["p"]
    assert p == pytest.approx(raw * A9 / 0.005) and p > A9
    # end to end: the NI hypothesis is the smallest p of the family, so it is judged at .05/9
    tests = {i: {"p": 1.0} for i in C21.HYPOTHESIS_IDS}
    tests["qwen:caution.retention_noninferior"] = t["qwen:caution.retention_noninferior"]
    assert not C21.decide(tests, "holm9_all_three")["holm"]["qwen:caution.retention_noninferior"]["reject"]


def test_calibration_threshold_and_cap():
    assert calibrated_score_p(0.005) == pytest.approx(A9) and calibrated_score_p(0.95) == 1.0


def test_no_silent_default_for_open_decisions():
    c, _ = _borderline()
    fam = {"g": 0.0}
    with pytest.raises(TypeError):
        C21.target_tests("qwen:caution", fam, fam, fam, c, True)
    with pytest.raises(TypeError):
        C21.decide({})
    with pytest.raises(C21.IncompleteData):
        C21.decide({}, "other")
    with pytest.raises(C21.IncompleteData):
        _target("qwen:caution", c, "cluster_betting", None)           # method named, cluster data missing


# ---- betting NI test
def test_betting_expected_e_value_exact_on_worst_case_nulls():
    """E[E] <= 1 by exact enumeration for two-point nulls whose type means average -.05, equal or unequal."""
    bet, m = C21.NI_BET, 0.05
    for hit, freq in ((1.0, (.05, .05)), (.5, (.1, .1)), (1.0, (.1, 0.)), (.5, (.2, 0.)), (.2, (.5, 0.))):
        J, total = 4, 0.0
        for bad in itertools.product((0, 1), repeat=2 * J):
            pr = math.prod((freq[i // J] if b else 1 - freq[i // J]) for i, b in enumerate(bad))
            x = [-hit * b for b in bad]
            total += pr * math.exp(cluster_betting_ni({"a": x[:J], "b": x[J:]}, m, bet)["log_e"])
        assert total <= 1 + 1e-12


def test_betting_size_in_the_reviewers_rare_loss_scenario():
    """10 % of templates lose 50 pp, true loss exactly 5 pp, 6 types x 30 templates."""
    rng, n, hits = random.Random(20261225), 4000, 0
    for _ in range(n):
        x = {t: [-0.5 if rng.random() < 0.1 else 0.0 for _ in range(30)] for t in TYPES}
        hits += cluster_betting_ni(x)["p"] <= 0.05 / 3
    assert hits / n <= 0.05 / 3


def test_betting_input_checks_and_direction():
    ok = {t: [0.0] * 60 for t in TYPES}
    assert cluster_betting_ni(ok)["p"] < 1e-6
    assert cluster_betting_ni({t: [-0.05] * 60 for t in TYPES})["p"] == 1.0
    for bad in ({"a": [0.0], "b": [0.0, 0.0]}, {"a": []}, {"a": [float("nan")]}, {"a": [-1.5]}):
        with pytest.raises(ValueError):
            cluster_betting_ni(bad)
    with pytest.raises(ValueError):
        cluster_betting_ni(ok, bet=1.06)


def test_retention_clusters_aggregation_and_fail_closed():
    base = {f"{t}{i}": {"type": t, "correct": 1} for t in TYPES for i in range(4)}
    real = {k: {"type": v["type"], "correct": 0 if k == "add0" else 1} for k, v in base.items()}
    cl = {k: f"{v['type']}-tpl{int(k[-1]) // 2}" for k, v in base.items()}
    out = C21.retention_clusters(base, real, cl)
    assert out["add"] == [-0.5, 0.0] and out["mul"] == [0.0, 0.0]
    with pytest.raises(C21.IncompleteData):
        C21.retention_clusters(base, real, {**cl, "mul0": "add-tpl0"})    # one cluster, two types
    with pytest.raises(C21.IncompleteData):
        C21.retention_clusters(base, real, {**cl, "add0": "extra"})       # unequal cluster numbers
    with pytest.raises(C21.IncompleteData):
        C21.retention_clusters(base, real, {k: v for k, v in cl.items() if k != "add0"})


# ---- multiplicity
def test_iut3_confirms_every_target_that_holm9_confirms():
    rng, extra, any9 = random.Random(3), 0, 0
    for _ in range(5000):
        tests = {i: {"p": 1.0 if rng.random() < .05 else 10 ** rng.uniform(-4, -1)} for i in C21.HYPOTHESIS_IDS}
        ok = [{t for t, v in C21.decide(tests, s)["verdict"].items() if v.startswith("confirmed")}
              for s in C21.MULTIPLICITY_SCHEMES]
        assert ok[0] <= ok[1]
        any9 += bool(ok[0]); extra += ok[0] < ok[1]
    assert any9 > 50 and extra > 50                                       # the comparison is not vacuous


def test_iut3_components_are_descriptive_only():
    tests = {i: {"p": 1e-6} for i in C21.HYPOTHESIS_IDS}
    tests["qwen:exploration.vs_bank"] = {"p": 0.4}
    d = C21.decide(tests, "iut_holm3")
    assert d["components"] == "descriptive" and set(d["holm"]) == set(C21.TARGETS)
    assert d["verdict"]["qwen:exploration"] == "not demonstrated" and d["verdict"]["qwen:caution"].startswith("confirmed")
