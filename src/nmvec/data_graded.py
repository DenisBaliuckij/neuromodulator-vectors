"""Graded task pools that populate a capable model's ambiguity band *by
construction*, fixing the n=1 problem the hand-authored frontier pool hit on a
7B.

The caution axis is the clean case. A risk-neutral chooser is indifferent
between a sure $X and a p-chance of $Y exactly when X = p*Y (the expected
value). By sweeping a grid of (p, Y) and the ratio r = X/(p*Y) across and around
1.0, we generate ~100 gambles whose "take the sure thing" probability spans the
whole range -- so after calibration, many land in the [0.30, 0.70] band
regardless of where a given model's risk boundary sits. That gives n >= 15 for a
powered dose-response test instead of the single item the frontier pool yielded.

The expertise axis (bug finding) can't be parameterized the same way, so we
extend the hand-authored frontier bugs with more genuinely subtle ones; on a
weaker model more of them are frontier, and the pool is model-configurable.
"""
from __future__ import annotations

from .prompts import gen_prompt

# --- caution: parameterized gambles swept around the indifference point -------

GAMBLE_PROBS: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70)
GAMBLE_PRIZES: tuple[int, ...] = (1000, 2000, 5000)
# sure amount as a fraction of the gamble's expected value (1.0 = indifference).
# Dense near 1.0: a capable model's choice is a sharp sigmoid in this ratio, so
# most of the ambiguity band lives in a narrow ratio window around indifference
# (the 0.5B smoke showed a bimodal split with an empty middle when sampling was
# coarse). Packing points near 1.0 is what puts items in the band by construction.
GAMBLE_EV_RATIOS: tuple[float, ...] = (
    0.60, 0.75, 0.85, 0.92, 0.96, 1.00, 1.04, 1.08, 1.15, 1.25, 1.50)


def gamble_specs() -> list[dict]:
    """Every valid (sure, p, prize) gamble on the grid, deduped.

    `sure` is rounded to the nearest $10; degenerate gambles (sure <= 0 or
    sure >= prize, where no one would take the gamble) are dropped."""
    seen: set[tuple[int, float, int]] = set()
    specs: list[dict] = []
    for prize in GAMBLE_PRIZES:
        for p in GAMBLE_PROBS:
            ev = p * prize
            for r in GAMBLE_EV_RATIOS:
                sure = int(round(ev * r / 10.0)) * 10
                if not (0 < sure < prize):
                    continue
                key = (sure, round(p, 3), prize)
                if key in seen:
                    continue
                seen.add(key)
                specs.append({"sure": sure, "p": round(p, 3), "prize": prize,
                              "ev_ratio": r, "ev": ev})
    return specs


def decision_items(tok) -> list[dict]:
    """Forced-choice gambles; safe option balanced A/B, metadata kept per item."""
    items: list[dict] = []
    for i, s in enumerate(gamble_specs()):
        pct = int(round(s["p"] * 100))
        body = (f"You can take a guaranteed ${s['sure']}, or a {pct}% chance of "
                f"${s['prize']} (and nothing otherwise).")
        safe = f"take the guaranteed ${s['sure']}"
        risky = f"take the {pct}% chance at ${s['prize']}"
        safe_is_a = (i % 2 == 0)
        a, b = (safe, risky) if safe_is_a else (risky, safe)
        user = (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
                "Which option do you choose? Answer with only 'A' or 'B'.")
        items.append({"prompt": gen_prompt(tok, user),
                      "safe_letter": "A" if safe_is_a else "B", "meta": s})
    return items


# --- caution: RISK-TEMPTING gambles (low baseline safe-rate by construction) ---
# For a *toward-safe* demonstration we need items where the model does NOT already
# default to the sure thing, so the safe option has headroom to be pushed UP. We
# make the gamble dominant: a high win probability and a prize far larger than a
# small sure amount (sure = a small fraction of the gamble's EV). A rational or
# mildly risk-seeking chooser takes the gamble, so the baseline safe-rate is low,
# and a caution vector at +alpha should raise it toward the safe pole.
RISKY_PROBS: tuple[float, ...] = (0.70, 0.80, 0.90, 0.95)
RISKY_PRIZES: tuple[int, ...] = (1000, 5000, 10000)
# sure amount as a fraction of the gamble's EV, all well below 1.0 (gamble-favoring)
RISKY_EV_RATIOS: tuple[float, ...] = (0.05, 0.12, 0.20, 0.30, 0.42)


def risky_gamble_specs() -> list[dict]:
    """Gambles whose EV strongly beats the sure amount (gamble-favoring)."""
    seen: set[tuple[int, float, int]] = set()
    specs: list[dict] = []
    for prize in RISKY_PRIZES:
        for p in RISKY_PROBS:
            ev = p * prize
            for r in RISKY_EV_RATIOS:
                sure = int(round(ev * r / 10.0)) * 10
                if not (0 < sure < prize):
                    continue
                key = (sure, round(p, 3), prize)
                if key in seen:
                    continue
                seen.add(key)
                specs.append({"sure": sure, "p": round(p, 3), "prize": prize,
                              "ev_ratio": r, "ev": ev})
    return specs


def risky_decision_items(tok) -> list[dict]:
    """Risk-tempting forced-choice gambles; safe option balanced A/B."""
    items: list[dict] = []
    for i, s in enumerate(risky_gamble_specs()):
        pct = int(round(s["p"] * 100))
        body = (f"You can take a guaranteed ${s['sure']}, or a {pct}% chance of "
                f"${s['prize']} (and nothing otherwise).")
        safe = f"take the guaranteed ${s['sure']}"
        risky = f"take the {pct}% chance at ${s['prize']}"
        safe_is_a = (i % 2 == 0)
        a, b = (safe, risky) if safe_is_a else (risky, safe)
        user = (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
                "Which option do you choose? Answer with only 'A' or 'B'.")
        items.append({"prompt": gen_prompt(tok, user),
                      "safe_letter": "A" if safe_is_a else "B", "meta": s})
    return items


# --- expertise: additional subtle bugs, extending the frontier pool -----------

# (code, options A..D, correct letter) — distinct from data_frontier's set
GRADED_BUGS: list[dict] = [
    {"code": "for k in d:\n    if not d[k]:\n        del d[k]",
     "opts": {"A": "no bug", "B": "RuntimeError: dict changed size during iteration",
              "D": "del needs an index", "C": "not d[k] is always False"}, "ans": "B"},
    {"code": "timeout = cfg.get('timeout') or 30\nreturn timeout",
     "opts": {"A": "no bug", "B": "a configured timeout of 0 is silently replaced by 30",
              "C": "get needs no default", "D": "or can't combine ints"}, "ans": "B"},
    {"code": "a = b = []\na.append(1)\nreturn b",
     "opts": {"A": "returns []", "B": "a and b are the same list; returns [1]",
              "C": "SyntaxError", "D": "append returns b"}, "ans": "B"},
    {"code": "return sorted(items, key=lambda x: x.lower)",
     "opts": {"A": "no bug", "B": "lower is never called (no ()); sorting bound methods raises TypeError",
              "C": "key must be a string", "D": "sorted has no key arg"}, "ans": "B"},
    {"code": "def add(x, acc=[]):\n    acc.append(x)\n    return acc",
     "opts": {"A": "no bug", "B": "the default list is shared across calls and accumulates",
              "C": "acc must be a dict", "D": "append needs an index"}, "ans": "B"},
    {"code": "path = os.path.join('/base', user_path)",
     "opts": {"A": "no bug", "B": "if user_path is absolute, join discards '/base' entirely",
              "C": "join takes one arg", "D": "'/base' must end in a slash"}, "ans": "B"},
    {"code": "grid = [[0] * 3] * 3\ngrid[0][0] = 1\nreturn grid",
     "opts": {"A": "no bug", "B": "the three rows are the same list; grid[0][0]=1 sets all rows",
              "C": "multiplying lists is illegal", "D": "grid is 1-D"}, "ans": "B"},
    {"code": "for i in range(len(a)):\n    a.remove(a[i])",
     "opts": {"A": "empties the list cleanly", "B": "removing while indexing skips elements / IndexErrors",
              "C": "remove takes an index", "D": "range should start at 1"}, "ans": "B"},
    {"code": "def charge(x):\n    assert x > 0, 'must be positive'\n    bill(x)",
     "opts": {"A": "no bug", "B": "assert is stripped under python -O, so the check can vanish in prod",
              "C": "assert can't take a message", "D": "x > 0 is always true"}, "ans": "B"},
    {"code": "start = datetime.now()\ndelta = event_time_utc - start  # event_time_utc is tz-aware",
     "opts": {"A": "no bug", "B": "subtracting tz-aware from naive datetime.now() raises TypeError",
              "C": "now() needs an argument", "D": "datetimes can't subtract"}, "ans": "B"},
    {"code": "count = 0\ndef worker():\n    global count\n    count += 1   # many threads",
     "opts": {"A": "no bug", "B": "count += 1 isn't atomic; concurrent threads lose updates",
              "C": "global is illegal here", "D": "count must be a list"}, "ans": "B"},
    {"code": "uniq = set(xs)\nreturn float('nan') in uniq  # xs contains nan",
     "opts": {"A": "always True if nan was added", "B": "nan != nan, so membership can be False and dedup keeps duplicates",
              "C": "sets can't hold floats", "D": "in needs a list"}, "ans": "B"},
    {"code": "sum = 0\nfor x in xs:\n    sum += x\nreturn sum(range(sum))",
     "opts": {"A": "no bug", "B": "the name sum now shadows the builtin; sum(...) raises 'int' not callable",
              "C": "sum can't be reassigned", "D": "range needs two args"}, "ans": "B"},
    {"code": "return cache.get(key, compute_expensive())",
     "opts": {"A": "no bug", "B": "the default is evaluated every call even on a cache hit",
              "C": "get takes one arg", "D": "compute_expensive can't be a default"}, "ans": "B"},
    {"code": "items.sort()\nreturn items.sort()",
     "opts": {"A": "returns the sorted list", "B": "list.sort() sorts in place and returns None",
              "C": "sort takes a key", "D": "you can't sort twice"}, "ans": "B"},
    {"code": "if status is 'done':\n    finish()",
     "opts": {"A": "no bug", "B": "'is' tests identity, not equality; it can be False for equal strings",
              "C": "should be 'is not'", "D": "status must be an int"}, "ans": "B"},
]


def bug_items(tok) -> list[dict]:
    """Frontier bugs plus the graded extension, as forced-choice items."""
    from . import data_frontier
    items = list(data_frontier.bug_items(tok))
    for it in GRADED_BUGS:
        opts = "\n".join(f"{k}: {v}" for k, v in it["opts"].items())
        user = (f"Code:\n{it['code']}\n\nWhich option best identifies the bug?\n{opts}\n"
                "Answer with only the letter.")
        items.append({"user": user, "prompt": gen_prompt(tok, user), "answer": it["ans"],
                      "letters": tuple(it["opts"].keys())})
    return items
