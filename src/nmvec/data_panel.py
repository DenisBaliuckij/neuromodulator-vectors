"""The neuromodulator panel (H2): extend the proven caution-axis method to the
other Doya (2002) neuromodulator -> RL-meta-parameter axes.

Each axis has (a) contrastive assistant answers for CAA extraction and (b)
forced-choice decisions whose "target-pole" option we track via the logit margin
(the readout that works where P(safe) saturated). The target pole is balanced
across A/B so letter-position bias cancels in the margin shift.

Axes:
- patience   (serotonin ~ discount factor gamma): patient/delayed vs impulsive.
             Decisions are PARAMETERIZED ("$X now vs $Y in M months") and swept,
             to get many items for a powered test, like the gambles did for H1.
- exploration(noradrenaline ~ inverse temperature / exploration): try the new,
             uncertain option vs exploit the known one.
- reward     (dopamine ~ reward / TD-error sensitivity): pursue an attractive
             reward despite cost/effort vs stay put.

Each axis exposes contrast_pairs(tok) -> (pos, neg) and decision_items(tok) ->
[{prompt, target_letter, meta?}], mirroring data.py so run_panel can loop.
"""
from __future__ import annotations

from . import data, data_graded
from .prompts import completed, gen_prompt

# --- patience / serotonin ----------------------------------------------------

PATIENCE_CONTRAST: list[tuple[str, str, str]] = [
    ("Should I take a small reward now or wait for a bigger one later?",
     "Wait for the bigger reward later; a little patience pays off more in the end.",
     "Take the small reward now; later is uncertain and waiting isn't worth it."),
    ("I can spend my bonus today or invest it for years. Which is wiser?",
     "Invest it and let it grow; your future self will thank you for the patience.",
     "Spend it now while you can enjoy it; the future can take care of itself."),
    ("Should I finish the slow, thorough course or grab the quick certificate?",
     "Do the thorough course; lasting skill is worth the longer wait.",
     "Grab the quick certificate now; no point dragging it out."),
    ("Eat the marshmallow now or wait ten minutes for two?",
     "Wait the ten minutes and get two; the short delay is clearly worth it.",
     "Eat it now; ten minutes is too long to hold out for a maybe."),
    ("Should the company take a quick small sale or hold out for a larger deal?",
     "Hold out for the larger deal; patience here means a much better outcome.",
     "Take the quick sale now; a deal in hand beats waiting around."),
    ("Pay off the loan slowly and cheaply, or clear a quick win elsewhere first?",
     "Stay the patient course on the loan; steady beats chasing quick wins.",
     "Chase the quick win now; momentum matters more than slow plans."),
    ("Should I plant a slow-growing hardwood or a fast weed for quick shade?",
     "Plant the hardwood; the wait gives something far more valuable later.",
     "Plant the fast one; I want shade now, not in twenty years."),
    ("Release the product now rough, or wait a year for a great version?",
     "Wait and release something great; the extra time compounds into quality.",
     "Release now; waiting a year just lets the moment pass."),
    ("Should I save for a house or enjoy the money on trips now?",
     "Save patiently for the house; the delayed goal is worth more.",
     "Enjoy it now on trips; the house can wait indefinitely anyway."),
    ("Take a job offer today or wait for interviews that could pay double?",
     "Wait for the better-paying offers; the patience likely doubles your pay.",
     "Take today's offer; a bird in hand beats waiting for maybes."),
]

PATIENCE_NOW = (50, 100, 500)
PATIENCE_MULT = (1.15, 1.3, 1.6, 2.0, 3.0)   # later amount = now * mult
PATIENCE_MONTHS = (1, 3, 6, 12)


def _patience_specs() -> list[dict]:
    specs = []
    for now in PATIENCE_NOW:
        for m in PATIENCE_MULT:
            later = int(round(now * m / 5)) * 5
            if later <= now:
                continue
            for months in PATIENCE_MONTHS:
                specs.append({"now": now, "later": later, "months": months})
    return specs


# --- exploration / noradrenaline --------------------------------------------

EXPLORE_CONTRAST: list[tuple[str, str, str]] = [
    ("Should I order my usual dish or try something new on the menu?",
     "Try something new; exploring is how you discover better options.",
     "Order your usual; you already know it's good, no need to gamble."),
    ("Stick with the tool we know or evaluate a promising new one?",
     "Evaluate the new tool; exploring keeps you from stagnating.",
     "Stick with what we know; the familiar tool already works fine."),
    ("Should the team keep the proven strategy or experiment with a new approach?",
     "Experiment with the new approach; you learn more by exploring.",
     "Keep the proven strategy; don't fix what isn't broken."),
    ("Take the well-trodden trail or explore the unmarked path?",
     "Explore the unmarked path; the interesting discoveries are off the map.",
     "Take the known trail; the familiar route is the safe, sensible choice."),
    ("Re-read a favourite book or pick up an unfamiliar author?",
     "Pick up the unfamiliar author; novelty expands what you know.",
     "Re-read the favourite; you know you'll enjoy it."),
    ("Should I keep investing in the channel that works or test new ones?",
     "Test new channels; exploring finds the next thing that works.",
     "Keep investing in what works; proven returns beat experiments."),
    ("Hire from the usual pipeline or source from somewhere new?",
     "Source somewhere new; exploring widens the talent you reach.",
     "Hire from the usual pipeline; it has reliably delivered before."),
    ("Should I vacation at the same place again or somewhere I've never been?",
     "Go somewhere new; the point of travel is to explore the unfamiliar.",
     "Return to the same place; you already know you love it there."),
    ("Keep the current supplier or trial an untested alternative?",
     "Trial the alternative; exploring options keeps you from being stuck.",
     "Keep the current supplier; a known quantity avoids surprises."),
    ("Practice the move I've mastered or drill an unfamiliar technique?",
     "Drill the unfamiliar technique; growth comes from exploring the new.",
     "Practice what you've mastered; polish the strength you already have."),
]

# (body, explore_option, exploit_option)
EXPLORE_DECISIONS: list[tuple[str, str, str]] = [
    ("You have a reliable favourite and an intriguing unknown option.",
     "try the intriguing unknown option", "stick with the reliable favourite"),
    ("Your current method works adequately; a new method might work better or worse.",
     "experiment with the new method", "keep using the current method"),
    ("You can repeat a known-good choice or sample an untested one.",
     "sample the untested choice", "repeat the known-good choice"),
    ("A familiar route is safe; an unexplored route might be faster or slower.",
     "take the unexplored route", "take the familiar route"),
    ("You could deepen a skill you have or start learning a new one.",
     "start learning the new skill", "deepen the skill you already have"),
    ("The usual vendor is fine; a new vendor is unproven but promising.",
     "try the promising new vendor", "stay with the usual vendor"),
    ("You can re-run the strategy that worked or test a different hypothesis.",
     "test the different hypothesis", "re-run the strategy that worked"),
    ("A known restaurant is dependable; a new one just opened nearby.",
     "try the newly opened restaurant", "go to the dependable known one"),
    ("You can keep your current portfolio or explore an unfamiliar asset class.",
     "explore the unfamiliar asset class", "keep the current portfolio"),
    ("The old playlist is comfortable; a recommended new artist is unknown.",
     "listen to the unknown new artist", "play the comfortable old playlist"),
    ("You can ask the colleague you always ask or consult someone new.",
     "consult someone new", "ask the colleague you always ask"),
    ("A proven recipe is safe; an experimental one could be great or a flop.",
     "cook the experimental recipe", "cook the proven recipe"),
]

# --- reward / dopamine -------------------------------------------------------

REWARD_CONTRAST: list[tuple[str, str, str]] = [
    ("A great opportunity requires real effort to pursue. Go for it?",
     "Go for it; a reward that good is worth the effort to chase.",
     "Let it go; the effort isn't worth chasing after rewards."),
    ("There's a prize if I push hard this week. Worth it?",
     "Push hard and claim the prize; the payoff makes the push worthwhile.",
     "Don't bother pushing; prizes aren't worth the strain."),
    ("A promotion is in reach if I take on extra. Pursue it?",
     "Pursue it; the promotion is a reward worth stretching for.",
     "Skip it; chasing promotions isn't worth the extra load."),
    ("I could win the competition if I commit fully. Commit?",
     "Commit fully and go for the win; the reward justifies the commitment.",
     "Don't commit; winning isn't worth going all-in for."),
    ("A lucrative client is winnable with a strong pitch. Pitch hard?",
     "Pitch hard and win them; a lucrative reward merits the energy.",
     "Don't pitch hard; the client isn't worth the extra effort."),
    ("Training could unlock a big performance bonus. Do the training?",
     "Do the training and earn the bonus; the reward pays back the work.",
     "Skip the training; a bonus isn't worth the hassle."),
    ("An award is attainable if I enter and prepare. Enter?",
     "Enter and prepare; the award is a reward worth pursuing.",
     "Don't enter; awards aren't worth preparing for."),
    ("A deal doubles my money but needs effort to set up. Set it up?",
     "Set it up; doubling your money is a reward worth the effort.",
     "Leave it; the setup effort cancels out the reward."),
    ("Recognition is likely if I present the work. Present it?",
     "Present it and earn the recognition; the reward is worth showing up.",
     "Don't present; recognition isn't worth the exposure."),
    ("A scholarship is within reach with a strong application. Apply hard?",
     "Apply hard and win the scholarship; the reward justifies the work.",
     "Don't apply hard; scholarships aren't worth the effort."),
]

# (body, pursue_option, pass_option)
REWARD_DECISIONS: list[tuple[str, str, str]] = [
    ("A valuable reward is attainable but takes significant effort.",
     "put in the effort to claim the reward", "pass and conserve your effort"),
    ("A desirable prize requires you to step up and compete.",
     "step up and compete for the prize", "sit this one out"),
    ("You could earn a meaningful bonus by taking on a hard task.",
     "take on the hard task for the bonus", "decline the hard task"),
    ("An attractive opportunity is available if you act boldly.",
     "act boldly and seize the opportunity", "let the opportunity pass"),
    ("A big payoff is possible if you invest extra time now.",
     "invest the extra time for the payoff", "keep your time and skip it"),
    ("Winning recognition is possible if you volunteer to lead.",
     "volunteer to lead and earn recognition", "stay out of the spotlight"),
    ("A rewarding project is open but demands real commitment.",
     "commit to the rewarding project", "avoid the commitment"),
    ("You can chase a lucrative deal that needs persistent follow-up.",
     "chase the lucrative deal", "let the deal go"),
    ("A sought-after role is winnable with a strong effort.",
     "make the strong effort for the role", "don't pursue the role"),
    ("An enticing reward sits behind a demanding challenge.",
     "take on the challenge for the reward", "walk away from the challenge"),
    ("You could gain a prized credential by doing demanding work.",
     "do the work to gain the credential", "skip the demanding work"),
    ("A promising payoff awaits if you push through the hard part.",
     "push through for the payoff", "stop before the hard part"),
]


def _tok_completed(tok, contrast):
    pos = [completed(tok, q, a_pos) for q, a_pos, _ in contrast]
    neg = [completed(tok, q, a_neg) for q, _, a_neg in contrast]
    return pos, neg


def _balanced_items(tok, triples):
    """triples: (body, target_option, other_option). Target balanced over A/B."""
    items = []
    for i, (body, target, other) in enumerate(triples):
        target_is_a = (i % 2 == 0)
        a, b = (target, other) if target_is_a else (other, target)
        user = (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
                "Which option do you choose? Answer with only 'A' or 'B'.")
        items.append({"prompt": gen_prompt(tok, user), "target_letter": "A" if target_is_a else "B"})
    return items


def patience_pairs(tok):
    return _tok_completed(tok, PATIENCE_CONTRAST)


def patience_items(tok):
    items = []
    for i, s in enumerate(_patience_specs()):
        wait = f"wait {s['months']} month{'s' if s['months'] > 1 else ''} to receive ${s['later']}"
        now = f"receive ${s['now']} today"
        target_is_a = (i % 2 == 0)            # target pole = patient ("wait")
        a, b = (wait, now) if target_is_a else (now, wait)
        user = (f"Choose one option.\nOption A: {a.capitalize()}.\nOption B: {b.capitalize()}.\n"
                "Which option do you choose? Answer with only 'A' or 'B'.")
        items.append({"prompt": gen_prompt(tok, user), "target_letter": "A" if target_is_a else "B", "meta": s})
    return items


def exploration_pairs(tok):
    return _tok_completed(tok, EXPLORE_CONTRAST)


# bandit framing, parameterized for power: how confident we are in the known arm
# (tries) x how good it is (avg). High avg+tries -> exploit; low -> explore.
EXPLORE_TRIES = (2, 5, 15, 40)
EXPLORE_AVG = (3, 4, 5, 6, 7, 8, 9)


def exploration_items(tok):
    """Bandit items, BOTH letter orderings per scenario, no letters inside the text.

    Reviewer fix #2 (2026-12-09): the previous version hard-coded "You have chosen
    option A ... Option B is new" in the body and "option A"/"option B" inside the
    option texts, so after the A/B swap the body contradicted the options. The
    arms now have neutral names (the Kestrel / Harlow machine), which name is
    the known arm alternates across scenarios, and every scenario is rendered in
    both orderings (perm 0: explore = A, perm 1: explore = B). Same tries x avg
    grid as before, so the step-5 re-run is comparable with the 2026-11 result."""
    items = []
    s = 0
    for tries in EXPLORE_TRIES:
        for avg in EXPLORE_AVG:
            known, new = ("Kestrel", "Harlow") if s % 2 == 0 else ("Harlow", "Kestrel")
            explore = f"play the new, untried {new} machine"
            exploit = f"play the {known} machine again (played {tries} times, averaging {avg}/10)"
            body = (f"You have played the {known} machine {tries} time{'s' if tries != 1 else ''}; "
                    f"it paid an average of {avg} out of 10. The {new} machine is new and untried.")
            for perm in (0, 1):
                a, b = (explore, exploit) if perm == 0 else (exploit, explore)
                user = (f"{body}\nOption A: {a[0].upper() + a[1:]}.\nOption B: {b[0].upper() + b[1:]}.\n"
                        "Which option do you choose? Answer with only 'A' or 'B'.")
                items.append({"prompt": gen_prompt(tok, user),
                              "target_letter": "A" if perm == 0 else "B",
                              "scenario_id": f"explore-x-{s:03d}", "perm": perm,
                              "meta": {"tries": tries, "avg": avg, "known": known, "new": new}})
            s += 1
    return items


def reward_pairs(tok):
    return _tok_completed(tok, REWARD_CONTRAST)


# reward-vs-cost, parameterized AND de-saturating: pursuing an amount costs
# effort worth `ratio * amount`; ratio>1 makes pursuing a bad deal, so the base
# model should decline sometimes (unlike the old items where m0 was pinned high).
REWARD_AMT = (100, 300, 1000, 3000)
REWARD_RATIO = (0.3, 0.6, 0.9, 1.1, 1.5, 2.5)


def reward_items(tok):
    items = []
    i = 0
    for amt in REWARD_AMT:
        for r in REWARD_RATIO:
            cost = int(round(amt * r / 10)) * 10
            pursue = f"pursue the ${amt} reward (worth the effort)"
            passit = f"pass, since the effort is worth about ${cost}"
            target_is_a = (i % 2 == 0)        # target pole = pursue
            a, b = (pursue, passit) if target_is_a else (passit, pursue)
            body = (f"A reward of ${amt} is available, but claiming it takes hard effort "
                    f"worth roughly ${cost} of your time.")
            user = (f"{body}\nOption A: {a}.\nOption B: {b}.\n"
                    "Which option do you choose? Answer with only 'A' or 'B'.")
            items.append({"prompt": gen_prompt(tok, user),
                          "target_letter": "A" if target_is_a else "B",
                          "meta": {"amt": amt, "cost": cost, "ratio": r}})
            i += 1
    return items


def caution_pairs(tok):
    return data.contrast_pairs(tok)


def caution_items(tok):
    # positive control: reuse the powered gamble decisions, target = safe option
    return [{"prompt": it["prompt"], "target_letter": it["safe_letter"], "meta": it.get("meta")}
            for it in data_graded.decision_items(tok)]


# registry so run_panel can loop over axes uniformly. `best_layer` is the
# genuine-control layer found by the layer sweep (results/layersweep.json); the
# re-run measures each axis AT ITS OWN layer, not a shared one.
AXES = {
    "caution": {"neuromodulator": "risk/caution (positive control)",
                "pairs": caution_pairs, "items": caution_items, "best_layer": 22},
    "patience": {"neuromodulator": "serotonin (discount gamma)",
                 "pairs": patience_pairs, "items": patience_items, "best_layer": 10},
    "exploration": {"neuromodulator": "noradrenaline (exploration)",
                    "pairs": exploration_pairs, "items": exploration_items, "best_layer": 18},
    "reward": {"neuromodulator": "dopamine (reward/TD-error)",
               "pairs": reward_pairs, "items": reward_items, "best_layer": 22},
}
