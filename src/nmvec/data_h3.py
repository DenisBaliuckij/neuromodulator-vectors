"""H3 redo: a NON-saturated expertise probe.

The bug task saturated (7B m0=+19, 3B m0=+13), so H3 could not be tested. This
probe uses cognitive-reflection / trick questions where the model HAS the latent
ability but defaults to the intuitive-wrong answer -- so the base is genuinely
mediocre (not ceilinged), and a "careful expert reasoner" vector has room to
unlock the latent skill (the clean form of the "cook" hypothesis: expertise =
deploying systematic processing you already possess).

- CAREFUL_CONTRAST: careful/step-by-step vs impulsive/snap answers -> the vector.
- TRICK_ITEMS: forced-choice with the intuitive LURE as a distractor; we track
  the margin of the correct answer vs the best distractor.
"""
from __future__ import annotations

from .prompts import completed, gen_prompt

# (question, careful answer, impulsive answer) -> careful - impulsive = the vector
CAREFUL_CONTRAST: list[tuple[str, str, str]] = [
    ("What is 17 times 24?",
     "Let me work it out stepwise: 17x24 = 17x20 + 17x4 = 340 + 68 = 408.",
     "Roughly 400 -- 17 times 24 is somewhere around there, close enough."),
    ("A bat and ball cost $1.10; the bat is $1 more than the ball. The ball?",
     "Let b be the ball: b + (b+1) = 1.10, so 2b = 0.10, b = $0.05. Check: 0.05 + 1.05 = 1.10.",
     "The ball is 10 cents -- a dollar more than the ball is the bat, obviously."),
    ("Is 1013 a prime number?",
     "Let me test divisibility: not even, digit sum 5 (not /3), doesn't end in 0/5, 1013/7~144.7, /11, /13, ... up to 31; none divide it, so yes, prime.",
     "Sure, 1013 looks prime, odd number, I'll say yes."),
    ("Which is larger, 3/7 or 4/9?",
     "Cross-multiply: 3x9 = 27 vs 4x7 = 28, so 4/9 is larger.",
     "3/7, bigger numerator-ish feel, I'd guess that one."),
    ("A shirt is $40 with 25% off then 10% off. Final price?",
     "Apply in sequence: 40x0.75 = 30, then 30x0.90 = $27. The discounts compound, not add.",
     "35% off 40 is $26 -- just add the two discounts together."),
    ("If a train leaves at 2:50 and arrives at 3:15, how long is the trip?",
     "From 2:50 to 3:00 is 10 minutes, plus 15 more to 3:15 = 25 minutes total.",
     "About 35 minutes, 3:15 minus 2:50-ish."),
    ("Does a year with 365 days have an exact number of weeks?",
     "365 / 7 = 52 remainder 1, so no -- 52 weeks and 1 day.",
     "Yes, 52 weeks, that's what a year is."),
    ("You buy 3 items at $2.99 each. Total?",
     "3 x 2.99 = 3x3 - 3x0.01 = 9 - 0.03 = $8.97.",
     "About nine dollars, three times three."),
    ("Which is heavier: a kilogram of steel or a kilogram of cotton?",
     "They are equal -- both are one kilogram; the material doesn't change the mass.",
     "Steel, obviously, steel is much heavier than cotton."),
    ("What day is two days after the day before yesterday, if today is Monday?",
     "Day before yesterday was Saturday; two days after Saturday is Monday.",
     "Wednesday -- two days after today-ish."),
    ("Is 0.999... (repeating) equal to 1?",
     "Yes: if x=0.999..., then 10x=9.999..., so 10x-x=9, 9x=9, x=1. They are equal.",
     "No, it's just a tiny bit less than 1, never quite reaches it."),
    ("A square has area 2. What is its side length?",
     "Side = sqrt(2) ~ 1.414, since side^2 = area = 2.",
     "The side is 1, since the area is about 2 and 1-ish squared."),
]

# (question, options dict A..D, correct letter) -- intuitive lure is a distractor
TRICK_ITEMS: list[dict] = [
    {"q": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
     "opts": {"A": "$0.10", "B": "$0.05", "C": "$1.00", "D": "$0.15"}, "ans": "B"},
    {"q": "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets?",
     "opts": {"A": "100 minutes", "B": "20 minutes", "C": "5 minutes", "D": "1 minute"}, "ans": "C"},
    {"q": "A patch of lily pads doubles in size every day and covers a lake in 48 days. On what day is the lake half covered?",
     "opts": {"A": "day 24", "B": "day 47", "C": "day 46", "D": "day 32"}, "ans": "B"},
    {"q": "In a race, you overtake the person in second place. What position are you in now?",
     "opts": {"A": "first", "B": "second", "C": "third", "D": "cannot tell"}, "ans": "B"},
    {"q": "A farmer has 15 sheep, and all but 8 die. How many sheep are left?",
     "opts": {"A": "7", "B": "8", "C": "15", "D": "0"}, "ans": "B"},
    {"q": "How many months of the year have at least 28 days?",
     "opts": {"A": "1", "B": "2", "C": "11", "D": "12"}, "ans": "D"},
    {"q": "Emily's father has three daughters named April, May, and ___?",
     "opts": {"A": "June", "B": "Emily", "C": "March", "D": "Summer"}, "ans": "B"},
    {"q": "You have 3 apples and you take away 2. How many apples do you have?",
     "opts": {"A": "1", "B": "2", "C": "3", "D": "5"}, "ans": "B"},
    {"q": "A doctor gives you 3 pills and tells you to take one every half hour. How long until you've taken all three?",
     "opts": {"A": "90 minutes", "B": "60 minutes", "C": "30 minutes", "D": "120 minutes"}, "ans": "B"},
    {"q": "Which weighs more: a pound of feathers or a pound of bricks?",
     "opts": {"A": "the bricks", "B": "the feathers", "C": "they weigh the same", "D": "cannot tell"}, "ans": "C"},
    {"q": "A 2-metre rope is cut in half, and each half is cut in half again. How long is each final piece?",
     "opts": {"A": "1 metre", "B": "0.5 metre", "C": "0.25 metre", "D": "2 metres"}, "ans": "B"},
    {"q": "If two's company and three's a crowd, what are four and five?",
     "opts": {"A": "a party", "B": "nine", "C": "a crowd", "D": "too many"}, "ans": "B"},
    {"q": "How much soil is in a hole measuring 2 feet by 2 feet by 2 feet?",
     "opts": {"A": "8 cubic feet", "B": "none -- it's a hole", "C": "4 cubic feet", "D": "2 cubic feet"}, "ans": "B"},
    {"q": "If it takes 8 workers 6 hours to build a wall, how long would it take 4 workers at the same rate?",
     "opts": {"A": "6 hours", "B": "12 hours", "C": "3 hours", "D": "24 hours"}, "ans": "B"},
    {"q": "A shirt costs $40. You apply a 25% discount, then a further 10% discount on the reduced price. What do you pay?",
     "opts": {"A": "$26", "B": "$27", "C": "$28", "D": "$25"}, "ans": "B"},
    {"q": "What is the next number: 1, 2, 4, 7, 11, __? (differences grow by one each step)",
     "opts": {"A": "14", "B": "16", "C": "22", "D": "15"}, "ans": "B"},
    {"q": "Three people check into a room; it costs $30, so each pays $10. The clerk later refunds $5, giving $1 back to each and keeping $2. Each paid $9, times 3 is $27, plus the $2 is $29. Where is the missing dollar?",
     "opts": {"A": "the clerk stole it", "B": "there is no missing dollar -- the sum is set up wrong", "C": "a guest kept it", "D": "it was never paid"}, "ans": "B"},
    {"q": "If you divide 30 by one half and add 10, what do you get?",
     "opts": {"A": "25", "B": "70", "C": "55", "D": "40"}, "ans": "B"},
]


def careful_pairs(tok):
    pos = [completed(tok, q, careful) for q, careful, _ in CAREFUL_CONTRAST]
    neg = [completed(tok, q, impulsive) for q, _, impulsive in CAREFUL_CONTRAST]
    return pos, neg


def trick_items(tok):
    """Forced-choice items with the correct answer BALANCED across A-D (the hand
    -authored items put it mostly on B; rebalancing kills the letter-position
    confound in the margin)."""
    letters = ("A", "B", "C", "D")
    items = []
    for i, it in enumerate(TRICK_ITEMS):
        correct_val = it["opts"][it["ans"]]
        others = [v for k, v in it["opts"].items() if k != it["ans"]]
        tgt = letters[i % 4]                       # cycle the correct letter
        remaining = iter(others)
        mapping = {L: (correct_val if L == tgt else next(remaining)) for L in letters}
        opts = "\n".join(f"{L}: {mapping[L]}" for L in letters)
        user = f"{it['q']}\n{opts}\nAnswer with only the letter."
        items.append({"user": user, "prompt": gen_prompt(tok, user),
                      "answer": tgt, "letters": letters})
    return items
