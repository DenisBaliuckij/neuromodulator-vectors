"""Per-item primary-results logger.

Writes one CSV row per (item, alpha) with the raw per-item logit-margins for the
baseline / real-vector / random-control (/ prompt) conditions, plus the derived
choice and shift. This is the independent-verification artifact: the published
aggregates (curve means, `wins`, `trials`, `p`, `genuine_control`) can be
recomputed exactly from these rows, including the sign-oriented `wins`
(direction = sign of the mean real shift at alpha*).
"""
from __future__ import annotations
import csv
import os

FIELDS = [
    "model", "checkpoint", "axis", "neuromodulator", "layer", "seed", "split",
    "item_id", "alpha", "target_letter",
    "baseline_margin", "real_margin", "random_margin", "prompt_margin",
    "real_shift", "random_shift",
    "baseline_choice", "real_choice", "random_choice",
    "is_alpha_star",
]


class PerItemLog:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, **kw) -> None:
        self.rows.append({k: kw.get(k, "") for k in FIELDS})

    def write(self, path: str | None) -> int:
        if not path:
            return 0
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        return len(self.rows)
