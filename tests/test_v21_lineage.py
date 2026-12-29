"""Lineage register: grouping rules, on synthetic candidates, plus the consistency of the real register."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import v21_lineage as L                                                 # noqa: E402


def c(i, tests="t", known="yes", verdict="usable"):
    return {"id": i, "tests": tests, "origin_known": known, "verdict": verdict}


def k(a, b, status="confirmed"):
    return {"a": a, "b": b, "status": status}


def test_links_are_transitive_and_suspected_links_join():
    assert L.clusters("abcd", [k("a", "b"), k("b", "c", "possible")]) == [{"a", "b", "c"}, {"d"}]


def test_link_through_a_candidate_of_another_test_joins():
    r = L.groups_for("t", [c("a"), c("x", "other"), c("b")], [k("a", "x"), k("x", "b")])
    assert r["groups"] == [["a", "b"]] and r["upper_bound_groups"] == 1


def test_unknown_origin_and_rejected_are_not_counted():
    r = L.groups_for("t", [c("a"), c("b", known="no"), c("d", verdict="rejected"), c("e", verdict="raw_only")], [])
    assert (r["candidates"], r["upper_bound_groups"], r["usable_as_is"]) == (4, 2, 1)


def test_bad_register_is_refused():
    with pytest.raises(ValueError):
        L.clusters("ab", [k("a", "z")])
    with pytest.raises(ValueError):
        L.clusters("aa", [])
    with pytest.raises(ValueError):
        L.groups_for("t", [c("a", known="")], [])


def test_groups_for_refuses_a_duplicate_id():
    """A dict built before the check would silently keep the last record: here the rejected one would hide the usable one."""
    with pytest.raises(ValueError, match="duplicate candidate id"):
        L.groups_for("t", [c("a"), c("a", verdict="rejected"), c("b")], [])


def test_leak_is_found_through_an_unassigned_middle():
    ln = [k("a", "m"), k("m", "s")]
    assert L.leaks({"a": "dev", "s": "sealed", "z": "sealed"}, ln, "amsz") == [{"a", "m", "s"}]
    assert L.leaks({"a": "dev", "z": "sealed"}, ln, "amsz") == []


def test_real_register():
    cs, ls = L.read(os.path.join(L.DIR, "candidates.csv")), L.read(os.path.join(L.DIR, "links.csv"))
    assert all(x["url"] and x["evidence"] for x in ls) and all(x["url"] and x["rights"] and x["reason"] for x in cs)
    n = {t: L.groups_for(t, cs, ls)["upper_bound_groups"] for t in ("caution", "exploration", "retention")}
    assert n == {"caution": 3, "exploration": 1, "retention": 2}
