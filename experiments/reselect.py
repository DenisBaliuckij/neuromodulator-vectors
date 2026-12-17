"""Apply the (revised) validation selection rule to saved validation results.

Reads results/.../validate_<model>/validate_<model>.json, re-runs
nmvec.confirm.select_candidate on the logged candidates (no model needed) and
writes selection.json next to it. Used after the 2026-12-12 rule revision; the
candidate numbers themselves are unchanged.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import confirm as C   # noqa: E402


def rule_2603411(cands: list[dict]) -> dict:
    """the FIRST v2 rule (commit 2603411): admissible as now; max |delta_vs_random|; pole = sign."""
    adm = [c for c in cands if c["retention_drop"] <= C.RETENTION_SELECT_MAX_DROP
           and c["letter_mass"] >= C.LETTER_MASS_MIN]
    if not adm:
        return {"selected": None, "n_candidates": len(cands), "n_admissible": 0}
    b = sorted(adm, key=lambda c: (-abs(c["delta_vs_random"]), abs(c["alpha"]), c["layer"]))[0]
    return {"selected": {"layer": b["layer"], "alpha": b["alpha"],
                         "pole": "named" if b["delta_vs_random"] > 0 else "other",
                         "validation_delta_vs_random_named": b["delta_vs_random"],
                         "validation_delta_vs_baseline_named": b["delta_vs_baseline"]},
            "rule": "max |dRand| (2603411)", "n_candidates": len(cands), "n_admissible": len(adm)}


def main(paths: list[str]) -> int:
    """v2.1 (audit E05): keep three things apart -- the selection WRITTEN BY THE RUN (with the commit the
    run recorded), the first rule recomputed independently from the logged candidates, and the revised
    rule. The 2026-12-12 version of this file stored the run's own selection under 'first_rule_selection',
    which for Mistral (validated after the rule change) was the REVISED rule."""
    out = {}
    for p in paths:
        r = json.load(open(p, encoding="utf-8"))
        man = json.load(open(os.path.join(os.path.dirname(p), "manifest.json"), encoding="utf-8"))
        key = "qwen" if "Qwen" in r["model"] else "mistral"
        for ax, d in r["axes"].items():
            sel = C.select_candidate(d["candidates"])
            out[f"{key}:{ax}"] = {
                "model": r["model"], "revision": r["revision"], "source": p,
                "selection_at_run": {**d["selection"], "run_started_utc": man["started_utc"],
                                     "run_commit_recorded": man.get("git_commit"),
                                     "commit_source": "NMVEC_GIT_COMMIT env of the run (not verified from git; E13)",
                                     "rule_in_force": ("max |dRand| (2603411)" if "rule" not in d["selection"]
                                                       else d["selection"]["rule"])},
                "rule_2603411_recomputed": rule_2603411(d["candidates"]),
                "rule_37dcd96_maxmin": sel,
                "reselected_by": "experiments/reselect.py (v2.1)"}
            print(f"{key}:{ax} -> first {out[f'{key}:{ax}']['rule_2603411_recomputed']['selected']} "
                  f"maxmin {sel['selected']}")
    dst = os.path.join(os.path.dirname(os.path.dirname(paths[0])), "selection.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
