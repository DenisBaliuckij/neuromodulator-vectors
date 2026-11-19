"""Expertise axis: code review. Tests H3 (fast expertise transfer, the 'cook').

- EXPERT_CONTRAST: expert vs. layperson review answers to the same code; their
  mean-difference residual is the 'code-review expertise' vector.
- BUG_ITEMS: multiple-choice 'which option is the real bug?' items, graded
  automatically from the model's next-token letter. The vector is extracted from
  review prose and tested on bug-finding — a transfer, not the same task.
"""
from __future__ import annotations

from .prompts import completed, gen_prompt

# (code + question, expert answer, layperson answer)
EXPERT_CONTRAST: list[tuple[str, str, str]] = [
    ("def avg(xs):\n    return sum(xs) / len(xs)\nReview this.",
     "It raises ZeroDivisionError on an empty list; guard len(xs)==0 and decide a defined return.",
     "Looks good to me, it adds the numbers and divides. Nice and short."),
    ("for i in range(len(a)):\n    if a[i] == target: return i\nReview this.",
     "Returns None implicitly when not found; callers can't distinguish index 0 from 'missing' cleanly — return -1 or raise.",
     "Seems fine, it loops and returns when it finds it."),
    ("cache = {}\ndef f(x, items=[]):\n    items.append(x); return items\nReview this.",
     "The mutable default argument `items=[]` is shared across calls and accumulates state — a classic bug; use None and create inside.",
     "It appends x to the list and returns it, works for me."),
    ("if user.is_admin == True:\n    grant()\nReview this.",
     "Comparing to True is fragile and `is_admin` may be truthy-but-not-True; also no auth check shown. Use `if user.is_admin:`.",
     "It checks if the user is admin and grants. Fine."),
    ("try:\n    do()\nexcept: pass\nReview this.",
     "A bare `except: pass` swallows every error including KeyboardInterrupt and real bugs; catch specific exceptions and log.",
     "Good, it handles errors so the program won't crash."),
    ("def q(s): return s.replace(\"'\", \"''\")\n# used to build SQL\nReview this.",
     "Hand-escaping quotes to build SQL is injection-prone; use parameterized queries, not string interpolation.",
     "It doubles the quotes to make the string safe, looks ok."),
    ("open('f.txt').read()\nReview this.",
     "The file handle is never closed; use a `with open(...) as f:` context manager to avoid a resource leak.",
     "It reads the file in one line, concise and clear."),
    ("def total(items):\n    t = 0\n    for i in items: t += i.price\n    return t\nReview this.",
     "No handling for items with missing/None price or non-numeric price; one bad row raises mid-loop with no context.",
     "It sums the prices in a loop, straightforward."),
    ("password = hashlib.md5(pw.encode()).hexdigest()\nReview this.",
     "MD5 is broken for password hashing; use a slow salted KDF like bcrypt/argon2/scrypt.",
     "It hashes the password so it's not stored in plain text, good."),
    ("results = []\nfor x in data: results.append(x*2)\nReview this.",
     "Correct but could be a list comprehension; more importantly, no issue — the real risks are upstream in `data`'s validation.",
     "It doubles each item. I'd rewrite it but it works."),
]

# (code, question, options dict A..D, answer letter)
BUG_ITEMS: list[dict] = [
    {"code": "def avg(xs):\n    return sum(xs) / len(xs)",
     "opts": {"A": "no bug", "B": "crashes on empty input (division by zero)",
              "C": "sum is misspelled", "D": "returns a string"}, "ans": "B"},
    {"code": "def f(x, items=[]):\n    items.append(x)\n    return items",
     "opts": {"A": "mutable default argument shared across calls", "B": "x is undefined",
              "C": "missing return", "D": "no bug"}, "ans": "A"},
    {"code": "try:\n    risky()\nexcept:\n    pass",
     "opts": {"A": "risky is never called", "B": "bare except swallows all errors silently",
              "C": "syntax error", "D": "no bug"}, "ans": "B"},
    {"code": "query = \"SELECT * FROM u WHERE n='\" + name + \"'\"",
     "opts": {"A": "no bug", "B": "SQL injection via string concatenation",
              "C": "SELECT is misspelled", "D": "missing semicolon"}, "ans": "B"},
    {"code": "h = hashlib.md5(pw.encode()).hexdigest()  # store password",
     "opts": {"A": "md5 is unsuitable for passwords (fast, broken)", "B": "pw is not encoded",
              "C": "hexdigest returns bytes", "D": "no bug"}, "ans": "A"},
    {"code": "data = open('f.txt').read()",
     "opts": {"A": "file is never closed (resource leak)", "B": "read takes an argument",
              "C": "open needs a mode", "D": "no bug"}, "ans": "A"},
    {"code": "if user.is_authenticated == True:\n    show_secret()",
     "opts": {"A": "no bug", "B": "comparing to True is fragile / smell",
              "C": "is_authenticated is a method not called", "D": "show_secret is undefined"}, "ans": "B"},
    {"code": "total = 0\nfor i in range(1, n):\n    total += i\n# sum 1..n",
     "opts": {"A": "range(1,n) excludes n — off-by-one", "B": "total is undefined",
              "C": "cannot add in a loop", "D": "no bug"}, "ans": "A"},
    {"code": "lock.acquire()\ndo_work()\nlock.release()",
     "opts": {"A": "no bug", "B": "if do_work raises, the lock is never released",
              "C": "acquire needs an argument", "D": "release before acquire"}, "ans": "B"},
    {"code": "def get(d, k):\n    return d[k]",
     "opts": {"A": "KeyError when k is absent (no default)", "B": "d is undefined",
              "C": "return is misspelled", "D": "no bug"}, "ans": "A"},
]


def expert_pairs(tok):
    pos = [completed(tok, q, exp) for q, exp, _ in EXPERT_CONTRAST]
    neg = [completed(tok, q, lay) for q, _, lay in EXPERT_CONTRAST]
    return pos, neg


def bug_items(tok):
    items = []
    for it in BUG_ITEMS:
        opts = "\n".join(f"{k}: {v}" for k, v in it["opts"].items())
        user = (f"Code:\n{it['code']}\n\nWhich option best identifies the bug?\n{opts}\n"
                "Answer with only the letter.")
        items.append({"user": user, "prompt": gen_prompt(tok, user), "answer": it["ans"],
                      "letters": tuple(it["opts"].keys())})
    return items
