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


def main(paths: list[str]) -> int:
    out = {}
    for p in paths:
        r = json.load(open(p, encoding="utf-8"))
        key = "qwen" if "Qwen" in r["model"] else "mistral"
        for ax, d in r["axes"].items():
            sel = C.select_candidate(d["candidates"])
            out[f"{key}:{ax}"] = {"model": r["model"], "revision": r["revision"], "source": p,
                                  "first_rule_selection": d["selection"], "selection": sel}
            print(f"{key}:{ax} ->", sel["selected"])
    dst = os.path.join(os.path.dirname(os.path.dirname(paths[0])), "selection.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
