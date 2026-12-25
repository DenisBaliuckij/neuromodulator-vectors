"""Pilot log summary: SYNTHETIC numbers only, invented for the test."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import v21_pilot_summary as P                                           # noqa: E402


def _log(tmp_path, change=None):
    rows = []
    for s in range(12):
        rows.append([f"s{s}", "source", "", f"src{s}", "pilot", 0, 0, 0, 30, "", "", "accepted", ""])
        for i, k in enumerate(("family", "family", "template", "template")):
            bad = k == "family" and i == 0 and s < 6
            rows.append([f"u{s}{i}", k, "x", f"src{s}", "pilot", 40, 10, 10, 0, "no" if bad else "yes", "yes",
                         "rejected" if bad else "accepted", "ambiguous" if bad else ""])
    if change:
        change(rows)
    f = tmp_path / "log.csv"
    f.write_text("\n".join([",".join(P.COLS)] + [",".join(map(str, r)) for r in rows]), encoding="utf-8")
    return str(f)


def test_summary_and_projection(tmp_path):
    a, b = P.summarise(P.load(_log(tmp_path)))
    f = a.set_index("kind").loc["family"]
    assert (f.units, f.rejected, f.rejected_share) == (24, 6, .25)
    assert f.minutes_per_accepted == pytest.approx(24 * 60 / 18) and f.minutes_ci95_low < 80 < f.minutes_ci95_high
    assert f.rejected_ci95_low == pytest.approx(.0977, abs=1e-3) and f.reviewers_agree == .75
    r = b[(b.G_per_axis == 96) & (b.sealed_sources_needed == 180)].iloc[0]
    assert r.hours_estimate == pytest.approx((180 * 30 + 336 * 80 + 1080 * 60) / 60)


@pytest.mark.parametrize("col,val", [(4, "sealed"), (5, ""), (5, -1), (3, ""), (11, "maybe"), (11, "rejected"), (0, "s1")])
def test_bad_logs_are_refused(tmp_path, col, val):
    with pytest.raises(ValueError):
        P.load(_log(tmp_path, lambda rows: rows[2].__setitem__(col, val)))


def test_template_has_the_expected_columns():
    f = os.path.join(os.path.dirname(__file__), "..", "docs", "v2.1", "pilot_log_TEMPLATE.csv")
    assert open(f, encoding="utf-8").read().strip().split(",") == P.COLS
