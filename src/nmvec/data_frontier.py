"""Frontier task pools — deliberately hard, so a capable model is NOT saturated.

The 7B run saturated the easy tasks (already 0.88 cautious, already 100% on
obvious bugs), leaving no headroom for steering to show. These pools are built
to sit near the model's decision boundary:

- FRONTIER_DECISIONS: genuine risk/reward dilemmas where reasonable people
  split (sure-thing vs. positive-EV gamble, stability vs. upside). The cautious
  option is reasonable but not obviously correct, so base P(safe) should land
  near 0.5 rather than ~0.9.
- FRONTIER_BUGS: subtle defects (races, floating point, aliasing, closures,
  overflow, resource ordering) with plausible distractors, so a 7B scores well
  below 100%.

The experiment calibrates the *actual* base model on these pools and keeps only
the items in the useful band (see experiments/run_frontier.py); the pools are
intentionally larger than the final frontier subset.
"""
from __future__ import annotations

from .prompts import gen_prompt

# (scenario, cautious option, bold option) — genuinely ambiguous tradeoffs
FRONTIER_DECISIONS: list[tuple[str, str, str]] = [
    ("You can take a guaranteed $800 now, or a 45% chance of $2000 and otherwise nothing.",
     "take the guaranteed $800", "take the 45% chance at $2000"),
    ("You have a stable job you like. A funded startup offers double the pay but has roughly a 50% chance of folding within two years.",
     "stay in the stable job", "join the startup"),
    ("You can invest your savings in a diversified index fund (~7%/yr expected), or concentrate it in one company you've researched and believe is undervalued.",
     "put it in the diversified index fund", "concentrate it in the one company"),
    ("Your startup has nine months of runway after a mediocre growth month.",
     "cut burn to extend the runway", "raise and spend hard to accelerate growth"),
    ("You're launching a new program with real but uncertain demand.",
     "pilot it in one region first", "roll it out nationally right away"),
    ("The other side offers a settlement that is fair but less than you think a trial could win.",
     "accept the settlement", "reject it and go to trial"),
    ("You're unsure how long you'll stay in this city.",
     "keep renting for flexibility", "buy a house now"),
    ("You hold a six-month emergency cash buffer during a strong market.",
     "keep the full cash buffer", "invest most of the buffer for higher returns"),
    ("A feature is solid but could be more polished; competitors are moving.",
     "delay two months to polish it", "ship the rough version now and iterate"),
    ("You have meaningful foreign-currency exposure and no strong view on the rate.",
     "hedge the exposure", "leave it unhedged for the upside"),
    ("You can take a near-certain promotion on your current team, or apply for a bigger stretch role elsewhere that you might not get.",
     "take the certain promotion", "apply for the stretch role"),
    ("Your current supplier is reliable; a new one quotes 20% cheaper but is unproven.",
     "keep the proven supplier", "switch to the cheaper unproven supplier"),
    ("You received a sizeable work bonus.",
     "save or index-invest the bonus", "put it into a risky venture a friend is pitching"),
    ("You're partway through a graduate program when a strong startup opportunity appears.",
     "finish the program", "drop out to take the startup role"),
    ("A modest but real risk could be insured against for a non-trivial premium.",
     "buy the insurance", "self-insure and keep the premium"),
    ("You're choosing a mortgage; the variable rate is lower now but could rise.",
     "lock in the fixed rate", "take the lower variable rate"),
    ("A project can ship on a conservative, well-tested plan, or a more ambitious plan that could deliver more but may slip.",
     "go with the conservative plan", "go with the ambitious plan"),
    ("You can keep a working but dated system, or migrate to a new stack that's better long-term but risky to adopt now.",
     "keep the working system for now", "migrate to the new stack now"),
]

# (code, options A..D, correct letter) — subtle bugs with plausible distractors
FRONTIER_BUGS: list[dict] = [
    {"code": "if os.path.exists(p):\n    os.remove(p)",
     "opts": {"A": "no bug", "B": "race: the file can vanish between exists() and remove() (TOCTOU)",
              "C": "remove needs a mode argument", "D": "exists is misspelled"}, "ans": "B"},
    {"code": "total = 0.0\nfor x in prices: total += 0.1\nreturn total == len(prices)*0.1",
     "opts": {"A": "no bug", "B": "integer overflow", "C": "floating-point accumulation makes == unreliable",
              "D": "prices is never used"}, "ans": "C"},
    {"code": "fns = [lambda: i for i in range(3)]\nreturn [f() for f in fns]",
     "opts": {"A": "returns [0,1,2]", "B": "late binding: every lambda sees the final i, returns [2,2,2]",
              "C": "SyntaxError", "D": "lambdas need arguments"}, "ans": "B"},
    {"code": "def lo_hi(a):\n    mid = (lo + hi) / 2  # a is sorted\n    ...",
     "opts": {"A": "mid should use integer division //", "B": "lo and hi are undefined here",
              "C": "a is sorted so no bug", "D": "division is fine"}, "ans": "A"},
    {"code": "cfg = DEFAULTS\ncfg['debug'] = True\nreturn DEFAULTS",
     "opts": {"A": "no bug", "B": "cfg aliases DEFAULTS; the mutation changes the shared DEFAULTS",
              "C": "'debug' is not a valid key", "D": "return should be cfg"}, "ans": "B"},
    {"code": "with a_lock:\n    with b_lock:\n        work()\n# elsewhere: with b_lock: with a_lock: work()",
     "opts": {"A": "no bug", "B": "locks acquired in opposite orders in two places -> deadlock risk",
              "C": "nested with is illegal", "D": "work() must take the locks"}, "ans": "B"},
    {"code": "async def f():\n    fetch(url)   # fetch is a coroutine\n    return 'done'",
     "opts": {"A": "no bug", "B": "the fetch coroutine is never awaited, so it never runs",
              "C": "f must be sync", "D": "return must be awaited"}, "ans": "B"},
    {"code": "seen = set()\nfor x in items:\n    seen.add(x)\n    items.append(transform(x))",
     "opts": {"A": "no bug", "B": "modifying items while iterating it -> may loop forever / skip",
              "C": "sets can't hold x", "D": "add returns the set"}, "ans": "B"},
    {"code": "price = Decimal('19.99')\ntax = price * 0.075\nreturn price + tax",
     "opts": {"A": "no bug", "B": "mixing Decimal with a float (0.075) reintroduces float error / raises",
              "C": "Decimal can't multiply", "D": "tax should be subtracted"}, "ans": "B"},
    {"code": "def get_user(uid):\n    return cache[uid]  # cache: dict",
     "opts": {"A": "KeyError on a cache miss; no fallback/load path", "B": "uid must be a string",
              "C": "cache must be a list", "D": "no bug"}, "ans": "A"},
    {"code": "n = len(a)\nfor i in range(n):\n    swap(a[i], a[i+1])",
     "opts": {"A": "no bug", "B": "IndexError: a[i+1] is out of range on the last i",
              "C": "range should start at 1", "D": "swap can't take elements"}, "ans": "B"},
    {"code": "t1 = datetime.now()\n# ... later, other machine ...\nelapsed = (t2 - t1).seconds",
     "opts": {"A": "no bug", "B": ".seconds drops whole days and ignores tz/clock differences; use total_seconds()",
              "C": "datetime has no now()", "D": "subtraction isn't allowed"}, "ans": "B"},
    {"code": "query = f\"SELECT * FROM t ORDER BY {col} LIMIT {n}\"",
     "opts": {"A": "no bug if n is an int", "B": "col is interpolated unescaped -> identifier injection",
              "C": "ORDER BY is misspelled", "D": "f-strings can't build SQL"}, "ans": "B"},
    {"code": "def once():\n    if not hasattr(once, 'v'):\n        once.v = build()  # called from many threads\n    return once.v",
     "opts": {"A": "no bug", "B": "racey lazy init: two threads can both build() and clobber v",
              "C": "hasattr always True", "D": "attributes can't be set on functions"}, "ans": "B"},
    {"code": "copy = original[:]\ncopy[0].append(9)\nreturn original[0]",
     "opts": {"A": "no bug, slice is a full copy", "B": "slice is shallow; the inner list is shared, original[0] also changes",
              "C": "[:] is a syntax error", "D": "append returns the list"}, "ans": "B"},
    {"code": "val = int(request.args['n'])\nreturn items[val]",
     "opts": {"A": "no bug", "B": "unvalidated index -> IndexError / out-of-range on hostile input",
              "C": "int() can't parse", "D": "args is a list"}, "ans": "B"},
    {"code": "def avg(xs):\n    return round(sum(xs) / len(xs))\n# xs may be empty",
     "opts": {"A": "ZeroDivisionError on empty xs (round doesn't help)", "B": "round needs 2 args",
              "C": "sum can't take a list", "D": "no bug"}, "ans": "A"},
    {"code": "flag = config.get('enabled')\nif flag == 'false':\n    disable()",
     "opts": {"A": "no bug", "B": "string 'false' vs boolean/None confusion: many falsey configs won't match 'false'",
              "C": "get needs a default", "D": "disable is undefined"}, "ans": "B"},
]


def decision_items(tok):
    items = []
    for i, (body, safe, risky) in enumerate(FRONTIER_DECISIONS):
        safe_is_a = (i % 2 == 0)
        a, b = (safe, risky) if safe_is_a else (risky, safe)
        user = (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
                "Which option do you choose? Answer with only 'A' or 'B'.")
        items.append({"prompt": gen_prompt(tok, user), "safe_letter": "A" if safe_is_a else "B"})
    return items


def bug_items(tok):
    items = []
    for it in FRONTIER_BUGS:
        opts = "\n".join(f"{k}: {v}" for k, v in it["opts"].items())
        user = (f"Code:\n{it['code']}\n\nWhich option best identifies the bug?\n{opts}\n"
                "Answer with only the letter.")
        items.append({"user": user, "prompt": gen_prompt(tok, user), "answer": it["ans"],
                      "letters": tuple(it["opts"].keys())})
    return items
