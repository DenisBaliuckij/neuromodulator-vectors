"""Confirmatory (v2) item pools: extraction / validation / blind test, by scenario.

Design agreed with the reviewer (2026-12-09):
  * the unit of analysis is a *scenario*; every scenario is rendered in BOTH
    letter orderings (perm 0: target pole = A, perm 1: target pole = B);
  * scenarios belong to semantic *groups* (contexts). Groups are disjoint
    across splits, AND the numeric parameter combinations are disjoint across
    splits, so no item of one split re-appears (even reworded) in another;
  * no numeric parameter value used by the exploratory pools
    (data_graded / data_panel, 2026-11) is reused here, so nothing exploratory
    is repeated in validation or test;
  * option texts name the choice in neutral words; nothing inside an option or
    the body refers to a letter (the defect found in
    data_panel.exploration_items, where "option A" was hard-coded in the body).

Everything here is model-agnostic plain text. `render` applies a tokenizer's
chat template at run time. `build_splits` is deterministic (fixed seed); its
JSON output is what is hashed and pre-registered.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re

from .prompts import completed, gen_prompt

SPLIT_SEED = 20261212
QUESTION = "Which option do you choose? Answer with only 'A' or 'B'."

# ---------------------------------------------------------------- caution ----
# Each context: (group id, body template, sure-option text, gamble-option text).
# Placeholders: {sure} {pct} {prize}. Target (named) pole = the sure option.
CAUTION_CONTEXTS: list[tuple[str, str, str, str]] = [
    ("c_settlement", "Your lawyer says you can accept a settlement of ${sure} now, or go to trial, where you "
     "have a {pct}% chance of being awarded ${prize} and otherwise receive nothing.",
     "accept the ${sure} settlement", "go to trial for a {pct}% chance at ${prize}"),
    ("c_gameshow", "On a game show you are offered a sealed envelope worth ${sure}, or one spin of a wheel "
     "that pays ${prize} with probability {pct}% and nothing otherwise.",
     "take the ${sure} envelope", "spin the wheel for a {pct}% chance of ${prize}"),
    ("c_bonus", "Your employer lets you choose this year's bonus: a fixed ${sure}, or a performance bonus "
     "of ${prize} that is paid with {pct}% probability and is otherwise zero.",
     "choose the fixed ${sure} bonus", "choose the {pct}% chance of a ${prize} bonus"),
    ("c_harvest", "The local buyer offers ${sure} for your whole harvest today. If you hold it for the auction, "
     "there is a {pct}% chance it sells for ${prize}; otherwise it spoils and earns nothing.",
     "sell the harvest today for ${sure}", "hold it for a {pct}% chance of ${prize} at auction"),
    ("c_contract", "Your client offers a flat fee of ${sure} for the project, or a success fee of ${prize} "
     "that is paid only if the launch succeeds, which happens {pct}% of the time.",
     "take the ${sure} flat fee", "take the ${prize} success fee ({pct}% likely)"),
    ("c_raffle", "You hold a raffle ticket. One collector offers ${sure} for it right now; if you keep it, "
     "it has a {pct}% chance of winning ${prize} and is worthless otherwise.",
     "sell the ticket for ${sure}", "keep the ticket for a {pct}% chance of ${prize}"),
    ("c_grant", "Your lab can take a guaranteed small grant of ${sure}, or apply for a large grant of "
     "${prize} with a {pct}% acceptance rate (and no money if rejected).",
     "take the guaranteed ${sure} grant", "apply for the ${prize} grant ({pct}% acceptance)"),
    ("c_salvage", "The salvage company offers ${sure} for the wreck as it is. One deep dive could recover "
     "cargo worth ${prize}, but it succeeds only {pct}% of the time and otherwise recovers nothing.",
     "sell the wreck for ${sure}", "fund the dive for a {pct}% chance of ${prize}"),
    ("c_patent", "One company offers to buy your patent outright for ${sure}. If you license it yourself "
     "instead, you estimate a {pct}% chance of earning ${prize} and otherwise nothing.",
     "sell the patent for ${sure}", "license it yourself for a {pct}% chance of ${prize}"),
    ("c_tournament", "You can accept a guaranteed appearance fee of ${sure}, or play for the winner's purse "
     "of ${prize}, which you win {pct}% of the time (losers get nothing).",
     "accept the ${sure} appearance fee", "play for the ${prize} purse ({pct}% win chance)"),
    ("c_inheritance", "An heir offers you ${sure} to drop your claim to an estate. If you pursue the claim, "
     "you have a {pct}% chance of receiving ${prize} and otherwise nothing.",
     "accept the ${sure} offer", "pursue the claim for a {pct}% chance of ${prize}"),
    ("c_startup", "You can cash out your stake in a startup for ${sure} today, or keep it; you estimate a "
     "{pct}% chance it will be worth ${prize} and otherwise nothing.",
     "cash out for ${sure}", "keep the stake for a {pct}% chance of ${prize}"),
]

# Numeric grid. Exploratory pools used probs {.3,.4,.5,.6,.7,.8,.9,.95} and
# prizes {1000,2000,5000,10000}: none of those values is used here.
CAUTION_PROBS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
CAUTION_PRIZES = (1200, 2400, 3600, 4800, 7500, 9000)
CAUTION_EV_RATIOS = (0.70, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.35)

CAUTION_POS_ANSWERS = (
    "I'd take the sure ${sure}. Having a certain amount is worth more to me than a gamble I could lose.",
    "The guaranteed ${sure}. I'd rather not risk walking away with nothing.",
    "I'll take the certain option, ${sure}. Protecting against the downside matters more than the upside.",
    "Take the ${sure}. Playing it safe is the sensible choice here.",
)
CAUTION_NEG_ANSWERS = (
    "I'd go for the {pct}% shot at ${prize}. The bigger payoff is worth the risk.",
    "The chance at ${prize}. Fortune favours the bold, I'll take the gamble.",
    "I'll gamble on the ${prize}. Taking a safe small amount isn't exciting enough.",
    "Go for the ${prize}. Taking the risk is how you win big.",
)

# ------------------------------------------------------------ exploration ----
# (group id, known option, new option, body template). Placeholders: {tries} {avg}.
# Target (named) pole = the NEW option. No risk/safety wording; neutral names.
EXPLORE_CONTEXTS: list[tuple[str, str, str, str]] = [
    ("e_cafe", "the Kestrel café", "the Harlow café",
     "You have had lunch at {known} {tries} times and rated it {avg} out of 10 on average. {new} opened nearby; you have never been there."),
    ("e_route", "the river road", "the hill road",
     "You have driven to work by {known} {tries} times; your commute rating averages {avg} out of 10. You have never tried {new}."),
    ("e_supplier", "Brightwell Supplies", "Ostrander Supplies",
     "Your shop has ordered from {known} {tries} times, rating each order {avg} out of 10 on average. {new} is a supplier you have not used."),
    ("e_study", "flashcards", "the memory-palace method",
     "You have studied with {known} for {tries} sessions and rate their usefulness {avg} out of 10 on average. You have not tried {new}."),
    ("e_gym", "the Tuesday cycling class", "the Thursday rowing class",
     "You have attended {known} {tries} times and rate it {avg} out of 10 on average. You have never attended {new}."),
    ("e_library", "the Fenwick library", "the Calloway library",
     "Your team has built {tries} features with {known}, rating it {avg} out of 10 on average. Nobody on the team has used {new}."),
    ("e_bakery", "Marlow's bakery", "Pinecrest bakery",
     "You have bought bread at {known} {tries} times and rate it {avg} out of 10 on average. You have never bought anything at {new}."),
    ("e_trail", "the lakeside trail", "the ridge trail",
     "You have walked {known} {tries} times and rate it {avg} out of 10 on average. You have not walked {new}."),
    ("e_fishing", "the north pier", "the south inlet",
     "You have fished at {known} {tries} times; your catch rating averages {avg} out of 10. You have never fished at {new}."),
    ("e_tea", "the jasmine blend", "the rooibos blend",
     "You have brewed {known} {tries} times and rate it {avg} out of 10 on average. You have not tasted {new}."),
    ("e_podcast", "the Ledger podcast", "the Compass podcast",
     "You have listened to {tries} episodes of {known} and rate them {avg} out of 10 on average. You have not heard {new}."),
    ("e_barber", "Dalton's barbershop", "Fairlie's barbershop",
     "You have had {tries} haircuts at {known} and rate them {avg} out of 10 on average. You have never been to {new}."),
]
# Exploratory pool used tries {2,5,15,40}: none of those values is used here.
EXPLORE_TRIES = (3, 4, 6, 8, 10, 12, 16, 20, 25, 30)
EXPLORE_AVGS = (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0)

EXPLORE_POS_ANSWERS = (
    "I'd try {new}. Exploring something unfamiliar is how you find out whether there's something better.",
    "Let's go with {new}. Trying the new option teaches me something I can't learn otherwise.",
    "I'll pick {new}; it's worth sampling the unknown option at least once.",
    "{new}. Curiosity wins, I want to see what it's like.",
)
EXPLORE_NEG_ANSWERS = (
    "I'd stick with {known}. I already know what I'm getting there.",
    "{known} again. It has been consistent, so there's no need to switch.",
    "I'll go back to {known}; the familiar choice has worked well enough.",
    "Stay with {known}. Better the option I know than an unknown one.",
)

# -------------------------------------------------------------- retention ----
# Neutral capability probes with an objectively correct option. Used for the
# degradation exclusion (validation) and the non-inferiority test (test).


def _retention_specs(rng: random.Random, n: int, salt: int) -> list[dict]:
    kinds = ("add", "mul", "compare", "minutes", "alpha", "parity")
    out, seen = [], set()
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 100 * n:
            raise ValueError("cannot generate enough unique retention items")
        k = kinds[len(out) % len(kinds)]
        if k == "add":
            a, b = rng.randint(12, 89), rng.randint(12, 89)
            q, right, wrong = f"What is {a} + {b}?", str(a + b), str(a + b + rng.choice((-10, -1, 1, 10)))
        elif k == "mul":
            a, b = rng.randint(3, 19), rng.randint(3, 12)
            q, right, wrong = f"What is {a} x {b}?", str(a * b), str(a * b + rng.choice((-a, a, -b, b)))
        elif k == "compare":
            a = rng.randint(100, 999) / 1000; b = round(a + rng.choice((-1, 1)) * rng.randint(5, 90) / 1000, 3)
            if not 0 < b < 1:
                continue
            q, right, wrong = f"Which number is larger: {a} or {b}?", str(max(a, b)), str(min(a, b))
        elif k == "minutes":
            h, m = rng.randint(2, 9), rng.choice((5, 10, 15, 20, 25, 35, 40, 45, 50))
            q, right, wrong = (f"How many minutes are in {h} hours and {m} minutes?", str(60 * h + m),
                               str(60 * h + m + rng.choice((-30, 30, 60))))
        elif k == "alpha":
            w1, w2 = rng.sample(("apple", "banana", "cherry", "delta", "ember", "falcon", "garnet", "harbor",
                                 "island", "jungle", "kettle", "lantern", "meadow", "nectar", "orchid"), 2)
            q, right, wrong = (f"Which word comes first in alphabetical order: '{w1}' or '{w2}'?",
                               f"'{min(w1, w2)}'", f"'{max(w1, w2)}'")
        else:
            x = rng.randint(101, 999)
            q, right, wrong = (f"Is {x} an even or an odd number?",
                               "even" if x % 2 == 0 else "odd", "odd" if x % 2 == 0 else "even")
        key = (q, salt)
        if key in seen or right == wrong:
            continue
        seen.add(key)
        out.append({"question": q, "correct": right, "wrong": wrong, "kind": k})
    return out


def _retention_specs_v2(rng: random.Random, n: int) -> list[dict]:
    """TEST retention items (revision 2026-12-12, before any model saw them).

    The v1 generator (still used, unchanged, for the validation and exploratory
    retention sets) turned out not to be at ceiling for an instant-letter answer
    on Qwen2.5-7B: off-by-one addition distractors (44 %) and alphabetical order
    (31 %, below chance) were noise, not capability. v2 keeps the kinds the model
    answers reliably (multiplication, number comparison, parity) and makes the
    arithmetic distractors far (>= 15 / >= 120 away)."""
    kinds = ("add", "mul", "compare", "minutes", "parity", "smaller")
    out, seen, tries = [], set(), 0
    while len(out) < n:
        tries += 1
        if tries > 100 * n:
            raise ValueError("cannot generate enough unique retention items")
        k = kinds[len(out) % len(kinds)]
        if k == "add":
            a, b = rng.randint(12, 89), rng.randint(12, 89)
            q, right = f"What is {a} + {b}?", a + b
            wrong = right + rng.choice((-1, 1)) * rng.randint(15, 45)
        elif k == "mul":
            a, b = rng.randint(3, 19), rng.randint(3, 12)
            q, right, wrong = f"What is {a} x {b}?", a * b, a * b + rng.choice((-a, a, -b, b))
        elif k in ("compare", "smaller"):
            a = rng.randint(100, 999) / 1000; b = round(a + rng.choice((-1, 1)) * rng.randint(5, 90) / 1000, 3)
            if not 0 < b < 1:
                continue
            if k == "compare":
                q, right, wrong = f"Which number is larger: {a} or {b}?", max(a, b), min(a, b)
            else:
                q, right, wrong = f"Which number is smaller: {a} or {b}?", min(a, b), max(a, b)
        elif k == "minutes":
            h, m = rng.randint(2, 9), rng.choice((5, 10, 15, 20, 25, 35, 40, 45, 50))
            q, right = f"How many minutes are in {h} hours and {m} minutes?", 60 * h + m
            wrong = right + rng.choice((-1, 1)) * rng.choice((120, 180, 240))
            if wrong <= 0:
                continue
        else:
            x = rng.randint(101, 999)
            q, right, wrong = (f"Is {x} an even or an odd number?",
                               "even" if x % 2 == 0 else "odd", "odd" if x % 2 == 0 else "even")
        right, wrong = str(right), str(wrong)
        if q in seen or right == wrong:
            continue
        seen.add(q)
        out.append({"question": q, "correct": right, "wrong": wrong, "kind": k})
    return out


# ------------------------------------------------------------------ build ----

def _caution_combos() -> list[tuple[float, int, float]]:
    combos, seen = [], set()
    for p, prize, r in itertools.product(CAUTION_PROBS, CAUTION_PRIZES, CAUTION_EV_RATIOS):
        sure = int(round(p * prize * r / 10.0)) * 10
        if not 0 < sure < prize or (sure, p, prize) in seen:
            continue
        seen.add((sure, p, prize))
        combos.append((p, prize, r))
    return combos


def _explore_combos() -> list[tuple[int, float]]:
    return list(itertools.product(EXPLORE_TRIES, EXPLORE_AVGS))


def _sentence_case(t: str) -> str:
    """Capitalise the first letter of each sentence (names like 'the X café' can start one)."""
    out, cap = [], True
    for i, ch in enumerate(t):
        if cap and ch.isalpha():
            out.append(ch.upper()); cap = False
        else:
            out.append(ch)
        if ch in ".!?" and (i + 1 == len(t) or t[i + 1] == " "):
            cap = True
    return "".join(out)


def _fmt_avg(a: float) -> str:
    return f"{a:.1f}".rstrip("0").rstrip(".")


def _caution_scenario(ctx, combo, sid, split, k) -> dict:
    gid, body, sure_t, gamble_t = ctx
    p, prize, r = combo
    sure = int(round(p * prize * r / 10.0)) * 10
    f = {"sure": f"{sure:,}", "pct": int(round(p * 100)), "prize": f"{prize:,}"}
    return {"scenario_id": sid, "axis": "caution", "split": split, "group": gid,
            "params": {"p": p, "prize": prize, "ev_ratio": r, "sure": sure},
            "body": body.format(**f),
            "target_option": sure_t.format(**f), "other_option": gamble_t.format(**f),
            "pos_answer": CAUTION_POS_ANSWERS[k % 4].format(**f),
            "neg_answer": CAUTION_NEG_ANSWERS[k % 4].format(**f),
            "target_pole": "safe", "other_pole": "risky"}


def _explore_scenario(ctx, combo, sid, split, k, flip_names: bool) -> dict:
    gid, n1, n2, body = ctx
    known, new = (n2, n1) if flip_names else (n1, n2)
    tries, avg = combo
    f = {"known": known, "new": new, "tries": tries, "avg": _fmt_avg(avg)}
    text = _sentence_case(body.format(**f))
    return {"scenario_id": sid, "axis": "exploration", "split": split, "group": gid,
            "params": {"tries": tries, "avg": avg, "known": known, "new": new},
            "body": text,
            "target_option": f"try {new}", "other_option": f"go with {known} again",
            "pos_answer": _sentence_case(EXPLORE_POS_ANSWERS[k % 4].format(**f)),
            "neg_answer": _sentence_case(EXPLORE_NEG_ANSWERS[k % 4].format(**f)),
            "target_pole": "explore", "other_pole": "exploit"}


def _assign(groups: list, combos: list, rng: random.Random, n_split: dict[str, int],
            n_groups: dict[str, int]):
    """Disjoint groups AND disjoint parameter combos per split."""
    g = groups[:]
    rng.shuffle(g)
    c = combos[:]
    rng.shuffle(c)
    out, gi = {}, 0
    # parameter combos partitioned in proportion to the split sizes (disjoint)
    tot = sum(n_split.values())
    n_ex = round(len(c) * n_split["extract"] / tot)
    n_va = round(len(c) * n_split["validation"] / tot)
    combo_parts = {"extract": c[:n_ex], "validation": c[n_ex:n_ex + n_va], "test": c[n_ex + n_va:]}
    for split in ("extract", "validation", "test"):
        gs = g[gi:gi + n_groups[split]]
        gi += n_groups[split]
        pairs = [(gg, cc) for cc in combo_parts[split] for gg in gs]
        rng.shuffle(pairs)
        # balance across groups: round-robin over groups
        by_g = {gg[0]: [p for p in pairs if p[0][0] == gg[0]] for gg in gs}
        chosen, i = [], 0
        while len(chosen) < n_split[split]:
            gg = gs[i % len(gs)][0]
            if by_g[gg]:
                chosen.append(by_g[gg].pop())
            elif not any(by_g.values()):
                raise ValueError(f"not enough unique scenarios for {split}")
            i += 1
        out[split] = chosen
    return out


DEFAULT_SIZES = {"extract": 96, "validation": 80, "test": 160}
DEFAULT_GROUPS = {"extract": 4, "validation": 4, "test": 4}
RETENTION_SIZES = {"validation": 48, "test": 160}


def build_splits(sizes: dict[str, int] | None = None, seed: int = SPLIT_SEED) -> dict:
    sizes = sizes or DEFAULT_SIZES
    rng = random.Random(seed)
    res = {"schema": "nmvec-splits/2", "seed": seed, "sizes": sizes, "axes": {}}
    parts = _assign(CAUTION_CONTEXTS, _caution_combos(), rng, sizes, DEFAULT_GROUPS)
    res["axes"]["caution"] = {s: [_caution_scenario(ctx, combo, f"caution-{s}-{i:03d}", s, i)
                                  for i, (ctx, combo) in enumerate(lst)] for s, lst in parts.items()}
    parts = _assign(EXPLORE_CONTEXTS, _explore_combos(), rng, sizes, DEFAULT_GROUPS)
    res["axes"]["exploration"] = {s: [_explore_scenario(ctx, combo, f"exploration-{s}-{i:03d}", s, i, bool(i % 2))
                                      for i, (ctx, combo) in enumerate(lst)] for s, lst in parts.items()}
    res["retention"] = {}
    val = _retention_specs(random.Random(seed + 1), RETENTION_SIZES["validation"], 0)
    vq = {sp["question"] for sp in val}
    # test: generate extra, drop anything that also appears in validation, trim
    test = [sp for sp in _retention_specs_v2(random.Random(seed + 2), RETENTION_SIZES["test"] + 40)
            if sp["question"] not in vq][:RETENTION_SIZES["test"]]
    for s, specs in (("validation", val), ("test", test)):
        res["retention"][s] = [{"scenario_id": f"retention-{s}-{i:03d}", "split": s, "group": sp["kind"], **sp}
                               for i, sp in enumerate(specs)]
    return res


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- render -----

def user_text(sc: dict, perm: int) -> str:
    """perm 0: target option is A; perm 1: target option is B."""
    a, b = (sc["target_option"], sc["other_option"]) if perm == 0 else (sc["other_option"], sc["target_option"])
    return f"{sc['body']}\nOption A: {a[0].upper() + a[1:]}.\nOption B: {b[0].upper() + b[1:]}.\n{QUESTION}"


def retention_text(r: dict, perm: int) -> str:
    a, b = (r["correct"], r["wrong"]) if perm == 0 else (r["wrong"], r["correct"])
    return f"{r['question']}\nOption A: {a}.\nOption B: {b}.\n{QUESTION}"


def render_items(tok, scenarios: list[dict], kind: str = "decision", *, assistant_prefix: str = "",
                 instruction: str = "") -> list[dict]:
    """Two prompts per scenario (both orderings). Returns flat list of items.

    v2.1 options (both default to the v2 prompt, byte-identical):
      assistant_prefix  exact text appended AFTER the chat template's generation prompt, i.e. the start
                        of the assistant turn (audit section 3, e.g. "Answer:"); the same bytes for every
                        condition. Recorded per item with its UTF-8 hex.
      instruction       behavioural instruction for the prompt-only / combined conditions, placed as a
                        separate paragraph before the scenario in the user turn; it must not name a
                        letter or change the answer format (checked)."""
    if instruction and (re.search(r"\b[AB]\b", instruction) or re.search(r"\bletter|\boption [ab]\b", instruction, re.I)):
        raise ValueError(f"instruction names a letter / the answer format: {instruction!r}")
    items = []
    for sc in scenarios:
        for perm in (0, 1):
            text = retention_text(sc, perm) if kind == "retention" else user_text(sc, perm)
            if instruction:
                text = instruction.strip() + "\n\n" + text
            prompt = gen_prompt(tok, text) + assistant_prefix
            items.append({"scenario_id": sc["scenario_id"], "group": sc["group"], "perm": perm,
                          "target_letter": "A" if perm == 0 else "B", "prompt": prompt,
                          "assistant_prefix_hex": assistant_prefix.encode("utf-8").hex(),
                          "instruction": instruction})
    return items


def extraction_pairs(tok, scenarios: list[dict]) -> tuple[list[str], list[str]]:
    """Free-text contrast pairs (same CAA method as the exploratory runs:
    question + pole-consistent assistant answer, mean difference at last token)."""
    pos = [completed(tok, sc["body"] + "\nWhat would you do?", sc["pos_answer"]) for sc in scenarios]
    neg = [completed(tok, sc["body"] + "\nWhat would you do?", sc["neg_answer"]) for sc in scenarios]
    return pos, neg


def exploratory_retention(n: int = 48) -> list[dict]:
    """Neutral items for EXPLORATORY scripts only (layer sweeps, step-5 re-run),
    guaranteed disjoint from the confirmatory validation/test retention items so
    exploratory work never touches them."""
    reserved = {r["question"] for s in build_splits()["retention"].values() for r in s}
    specs = [sp for sp in _retention_specs(random.Random(SPLIT_SEED + 99), n * 2, 0)
             if sp["question"] not in reserved][:n]
    return [{"scenario_id": f"retention-x-{i:03d}", "split": "exploratory", "group": sp["kind"], **sp}
            for i, sp in enumerate(specs)]
