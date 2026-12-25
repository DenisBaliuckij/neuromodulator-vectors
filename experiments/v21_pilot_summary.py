"""Summary of the curator pilot log (docs/v2.1/curator_pilot_DRAFT.md). No model, no sealed items.

  python experiments/v21_pilot_summary.py path/to/pilot_log.csv

Log: one row per source contacted (kind = source), family or template; columns as in docs/v2.1/pilot_log_TEMPLATE.csv.
Minutes are ALL minutes spent on the row, also for rejected ones. Hours per ACCEPTED unit = total minutes / accepted units.
Intervals: exact Clopper-Pearson for shares (units treated as independent, so optimistic if one source writes several),
bootstrap over SOURCES for minutes. Refuses a log that is incomplete or mentions sealed items.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from scipy import stats

COLS = ["unit_id", "kind", "axis_or_type", "source_id", "split", "minutes_author", "minutes_review1", "minutes_review2",
        "minutes_other", "review1", "review2", "verdict", "reject_reason"]
KINDS, MIN = ("source", "family", "template"), COLS[5:9]
# retention design -> sealed sources, sealed templates
RETENTION = {"360 sources x 1 template": (360, 360), "180 sources x 6 templates": (180, 1080), "150 sources x 6 templates": (150, 900)}


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={c: str for c in COLS if c not in MIN}, keep_default_na=False)
    if list(d.columns) != COLS:
        raise ValueError(f"columns must be {COLS}")
    if not len(d) or d.unit_id.duplicated().any() or (d.unit_id == "").any() or (d.source_id == "").any():
        raise ValueError("empty log, or missing / repeated unit_id, or missing source_id")
    if not d.kind.isin(KINDS).all() or not d.verdict.isin(["accepted", "rejected"]).all():
        raise ValueError("unknown kind or verdict; unfinished rows must be finished first")
    if (d.split != "pilot").any():
        raise ValueError("every row must have split = pilot: sealed items never enter this log")
    if ((d.verdict == "rejected") & (d.reject_reason == "")).any():
        raise ValueError("a rejected row needs a reason")
    m = d[MIN].apply(pd.to_numeric, errors="coerce")
    if m.isna().any().any() or (m < 0).any().any():
        raise ValueError("minutes must be non-negative numbers (0, not blank)")
    d[MIN] = m
    return d.assign(minutes=m.sum(axis=1), ok=d.verdict == "accepted")


def summarise(d: pd.DataFrame, reps: int = 4000, seed: int = 20261226) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng, src = np.random.default_rng(seed), sorted(d.source_id.unique())
    w = rng.multinomial(len(src), [1 / len(src)] * len(src), reps)             # bootstrap weights of the sources
    rows, per = [], {}
    for k in KINDS:
        x = d[d.kind == k]
        if not len(x) or not x.ok.any():
            continue
        n, bad = len(x), int((~x.ok).sum())
        g = x.groupby("source_id").agg(m=("minutes", "sum"), a=("ok", "sum")).reindex(src, fill_value=0)
        num, den = w @ g.m.to_numpy(float), w @ g.a.to_numpy(float)
        boot = np.where(den > 0, num / np.maximum(den, 1), np.inf)
        per[k] = (x.minutes.sum() / x.ok.sum(), *np.quantile(boot, [.025, .975], method="nearest"))
        both = x[(x.review1 != "") & (x.review2 != "")]
        rows.append({"kind": k, "units": n, "sources": x.source_id.nunique(), "rejected": bad, "rejected_share": bad / n,
                     "rejected_ci95_low": stats.beta.ppf(.025, bad, n - bad + 1) if bad else 0.,
                     "rejected_ci95_high": stats.beta.ppf(.975, bad + 1, n - bad) if bad < n else 1.,
                     "minutes_per_accepted": per[k][0], "minutes_ci95_low": per[k][1], "minutes_ci95_high": per[k][2],
                     "reviewers_agree": (both.review1 == both.review2).mean() if len(both) else np.nan})
    proj = []
    if set(per) == set(KINDS):
        for G in (64, 96, 128):
            for lab, (S, T) in RETENTION.items():
                need = {"source": max(G, S), "family": 2 * (24 + 16 + 32 + G), "template": T}
                proj.append({"G_per_axis": G, "retention_design": lab, "sealed_sources_needed": need["source"],
                             **{f"hours_{n}": sum(need[k] * per[k][i] for k in KINDS) / 60 for i, n in enumerate(("estimate", "low", "high"))}})
    return pd.DataFrame(rows), pd.DataFrame(proj)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    a, b = summarise(load(sys.argv[1]))
    print(a.round(3).to_string(index=False)); print("\nProjection (sealed sources + all families + sealed templates):")
    print(b.round(0).to_string(index=False) if len(b) else "not possible: no accepted source, family or template")
