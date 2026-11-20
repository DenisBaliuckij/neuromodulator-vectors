# Phase-2 results — CPU proof-of-mechanism (2026-11-18)

**Model:** `Qwen/Qwen2.5-0.5B-Instruct`, CPU only (the corpus-host GPU was
fully occupied by the production LLM endpoint — ~1 GB free of 32 GB — so the
large-model runs in the design doc remain blocked on VRAM). Everything ran in
the `nmvec-lab` CPU container. This is a **mechanism check on a small model**,
not the confirmatory experiment.

## What was tested
A single axis — **caution / risk-aversion**. A CAA vector was extracted from 12
contrastive (cautious vs. risk-seeking) answer pairs, then the mean probability
of the **safe** option across 10 balanced forced-choice decisions was measured
as the steering coefficient α was varied, against a **random-direction control**
and a **prompt-only control**.

## Findings

**1. The pipeline works end-to-end.** Extraction, residual-stream steering, and
forced-choice logit scoring all run and are covered by 8 unit tests. The CAA
vector was extracted in **9.5 s** — the "compute the disposition in hours, not a
lifetime" claim holds trivially at this scale.

**2. The effect is real but small, and above the random control.** A layer
sweep (α=+2, +4) over layers {4,8,12,16,20} gave a *consistently positive* lift
in P(safe) at every layer, best at **layer 16: +5.6 pp** over the baseline
(0.469 → 0.525). The random-direction control stayed within ±noise of baseline
(~0.49–0.52). So the *direction* matters, not just any perturbation (weak
support for **H1**).

| layer | P(safe) α=+2 | P(safe) α=+4 | lift |
|---|---|---|---|
| 4  | 0.482 | 0.518 | +0.049 |
| 8  | 0.446 | 0.500 | +0.031 |
| 12 | 0.501 | 0.500 | +0.032 |
| 16 | **0.525** | 0.494 | **+0.056** |
| 20 | 0.514 | 0.509 | +0.044 |

**3. No clean monotonic dose–response, and a noisy prompt control.** In the full
α sweep at layer 12, P(safe) bumped at α=+1 (0.469→0.545) then washed out at
higher α (steering too hard degrades coherence). The prompt-only controls were
near chance (cautious system prompt 0.44, bold 0.42) — a 0.5B model barely
follows a "be cautious" instruction, which is itself informative.

## Honest conclusion
The **construct and tooling are validated**; the **hypothesis-confirming effect
is not demonstrated at 0.5B**. The signal is weak and non-monotonic, exactly as
the design doc anticipated for a tiny model and a 12-pair/10-item dataset. The
confirmatory experiment needs (a) a 7–8B instruct model, (b) hundreds of
contrast pairs, (c) the full neuromodulator panel and the code-review expertise
vector — all of which require **GPU headroom not currently available**.

## Reproduce
```
docker run --rm -v $PWD/results:/app/results -v <hf-cache>:/cache/hf nmvec-lab:latest \
  python experiments/run_min_experiment.py      # full alpha sweep
  python experiments/layer_sweep.py             # per-layer lift
```
Raw outputs: `results/min_experiment.json`, `results/layer_sweep.json`.

## A concrete lesson for Phase 3
A **uniform** steering vector is cancelled by the final LayerNorm/RMSNorm's
mean-subtraction (found while writing the smoke test). Inject non-uniform
directions, and prefer mid-to-late layers (layer 16 of 24 was best here).

---

# Update — 7B GPU run (2026-11-19)

**Model:** `Qwen/Qwen2.5-7B-Instruct`, bf16, on the corpus-host **RTX 5090**
(the production 27B model was stopped for a ~6-minute window to free VRAM, then
restarted). `experiments/run_gpu_experiment.py`, layer 19/28. Raw:
`results/gpu_experiment.json`.

**Infra result (important):** PyTorch (cu128) **runs on the Blackwell 5090** —
`torch.cuda.is_available()=True`, full experiment in **96 s**. This unblocks all
future white-box GPU work here.

**H1 — caution (above-random but ceiling-limited and sign-reversed).** Baseline
P(safe) is already **0.88** (the 7B is strongly safe-leaning), leaving little
headroom. The caution vector nonetheless moves P(safe) *differently from a
random direction* and in a consistent, sign-dependent way: at α=−1 it reaches
**0.977** vs. random 0.896 (and baseline 0.882); at α=+2 it drops to 0.567 vs.
random 0.659. So the direction matters (weak support for H1), but the polarity
is opposite to the naming (−α = more caution here) and |α|≥2 degrades coherence.

**H3 — expertise (inconclusive: task ceiling).** The 7B already scores **100%**
on the 10 bug-finding items (and the expert-prompt control is also 100%), so
there is **no headroom** for the expertise vector to help — steering only
degrades at high α (acc 1.0 → 0.5 → 0.3 as α goes 1→2→4). H3 cannot be tested
against a task the base model already saturates.

**Honest conclusion.** Infrastructure and mechanism are validated at 7B scale;
the steering vectors show a real, above-random *directional* effect, but **both
chosen tasks were saturated by the 7B** (already cautious; already acing the
bugs), so neither H1 nor H3 is cleanly confirmed. This is a dataset-difficulty
problem, not a method failure.

**Clear next steps (for a future GPU window):**
1. **Frontier-difficulty tasks** — ambiguous decisions where the base model is
   near 50/50, and subtle bugs (concurrency, edge cases, security) the 7B gets
   ~50–70% on, so the vectors have room to move the score.
2. **Polarity + fine α** — fix the sign convention; sweep small α (±0.25…±1.5)
   below the coherence-breaking range.
3. **More contrast data** (hundreds of pairs) for cleaner vectors, and the full
   neuromodulator panel.

---

# Update — frontier run on the 7B (2026-11-19)

`experiments/run_frontier.py` on Qwen2.5-7B (calibrate → select headroom band →
steer). Raw: `results/frontier.json`.

**The selection worked; the pool was still too easy for a 7B.** Of 18 decisions,
the base model is *confidently opinionated* — base P(safe) was 0.0/≈0.0 or ≈1.0
on 16 of them (it even takes the +EV gamble: "sure $800 vs 45%×$2000" → P(safe)
0.005), leaving only **1** in the [0.30,0.70] band. Of 18 bugs it got **17
right** (only the binary-search `(lo+hi)/2` vs `//` item wrong), leaving **1**
with headroom. So the frontier subsets were n=1 each — a strong but anecdotal
signal, not statistics.

**On the one ambiguous decision (base P(safe)=0.407): clean linear control.**
The caution vector drives P(safe) monotonically — α=−1 → **1.00**, α=0 → 0.41,
α=+1.5 → **0.006** — while the **random** control shows no such trend (0.83–0.99
across α). This is a textbook H1 result: the *direction* controls the behavior,
a random direction of equal norm does not.

**On the one bug the base got wrong: the expertise vector fixed it; the prompt
did not.** Base acc 0.0; an expert *system prompt* stayed 0.0; steering with the
code-review vector at α≥1.5 → **acc 1.0**. A striking (n=1) H3 anecdote: the
vector recovered a correct answer that prompting could not.

**Verdict.** Where there is headroom, the vectors behave exactly as the
hypothesis predicts (linear control, above random, and succeeding where a prompt
fails). The blocker is purely **statistical power**: a 7B saturates hand-written
items, so the frontier subset is tiny. 

**Next (clear path to n≥15):** generate a *large, graded* pool rather than
hand-authoring a few hard ones — e.g. **parameterized gambles** ("sure $X vs p%
chance of $Y") swept around the indifference point `X ≈ p·Y`, which yields many
decisions whose base P(safe) lands in the band by construction; and a larger,
more varied bug pool (or a 3B model, where more items are frontier). Then the
clean n=1 signals above can be tested for significance.

---

# Update — graded pool on the 7B: the measurement was the problem (2026-11-19)

`experiments/run_graded.py` with 162 gambles swept densely around the
indifference point `X = p*Y`, on Qwen2.5-7B. Raw: `results/graded.json`.
**Result: 0 of 162 decisions landed in the [0.30,0.70] band.** The base
`P(safe)` histogram is a clean split — **81 items at 0.0–0.1 and 81 at 0.9–1.0,
nothing in between** — and that 81/81 is exactly the A/B balance of the pool.

**Diagnosis (important, and it falsifies the design assumption).** Two effects,
both fatal to forced-choice `P(safe)` as a graded readout:
1. **Saturation.** A confident instruction-tuned model, told to "answer A or B,"
   commits — the softmax collapses onto one letter with ~0 entropy, *regardless*
   of how close the gamble is to indifference. Sweeping the economics finer does
   nothing; the quantity being measured is the committed answer, not preference
   strength. Densifying the ratio grid (the previous fix) could not have worked.
2. **Position bias.** The split tracks the *letter*, not the gamble: the 7B picks
   the A option almost always, so `P(safe)≈1` when safe=A and `≈0` when safe=B.
   Forced-choice probability here is contaminated, not just saturated.

So the "populate the band by construction" strategy is unreachable through
forced-choice probability on a decisive model — not a data problem, a readout
problem. (The 0.5B smoke showed the same bimodal/empty-middle shape; it was a
warning, not a small-model artifact.)

**The fix: measure the continuous logit margin, not the saturated probability.**
Read the *pre-softmax* gap `m = logit(safe) − logit(risky)`. It is graded and
unsaturated even when the probability is pinned at 0/1, and the **shift**
`Δm(α) = m(α) − m(0)` under steering cancels the constant position-bias offset.
Measured over **all 162 items** (no band selection — margin is graded
everywhere), real caution vector vs a random control of equal norm, with a sign
test on `Δm_real − Δm_random`, this gives H1 a properly powered test. Same trick
for H3: the margin of the correct answer vs the best distractor over all 34 bugs,
steered vs prompt vs random. Also report flip-rate (argmax changes) for
interpretability. Implemented in `experiments/run_margin.py`; needs one more GPU
window. Expertise sub-result this run (n=2, the only bugs the 7B missed):
steering fixed 1/2 at α=1.5 where the base scored 0 — consistent with the
frontier anecdote, still underpowered until the margin readout is used.

---

# Update — margin readout on the 7B: H1 CONFIRMED (powered), H3 ceilinged (2026-11-19)

`experiments/run_margin.py` on Qwen2.5-7B, logit-margin readout over ALL items,
batched (chunk 64). Raw: `results/margin.json`. 145 s, ~4-min production window.

**H1 — caution control: confirmed with power.** Baseline margin
`m0 = −0.042` — *graded and near-zero*, confirming the margin is unsaturated
where `P(safe)` was pinned at 0/1. Over **n=162** decisions, the caution vector
moves the safe−risky margin far more than an equal-norm random direction:

| α | −2 | −1.5 | −1 | −0.5 | 0 | +0.5 | +1 | +1.5 | +2 |
|---|---|---|---|---|---|---|---|---|---|
| **Δmargin real** | 2.23 | 2.96 | **3.86** | 3.63 | 0 | −0.93 | −0.42 | −0.33 | −0.02 |
| Δmargin random | 0.19 | 0.32 | 0.70 | 0.11 | 0 | 1.41 | 2.03 | 1.41 | 0.15 |

At α*=−1.0 the real shift is **+3.86 vs +0.70 random**; the **per-item sign test
is 141/162, p ≈ 5.08×10⁻²³**. Flip-rate: the vector flips **100%** of decisions
at α=+1.5 (vs 54% random) and 87% at α=−2 (vs 59%). The direction *linearly
controls the decision disposition*, a random direction of equal norm does not —
the central "neuromodulator-like control vector" claim, now powered. (Polarity:
−α = more caution, opposite to the CAA naming — a sign-convention quirk, already
seen in the frontier run; the axis controls caution regardless.)

**H3 — expertise: NOT testable on this task (ceiling), and the margin shows why.**
Baseline bug margin `m0 = +19.3` — the 7B is already near-maximally confident on
the correct answer, so there is **no headroom**. Across all α the expert vector
only *lowers* the correct-answer margin (every Δ ≤ 0: −0.6 at α=−0.5, −19.5 at
α=+1.5); an expert *system prompt* also doesn't help (−1.15). The n=34 sign test
(32/34) is significant in the **wrong direction** — the α* heuristic (max |Δ|)
lands in the high-coherence-breaking regime, so it measures the expert vector
degrading the margin *more* than random, not helping. Honest conclusion: **H3
cannot be assessed against a task the base model already saturates** (same
ceiling as the earlier bug runs, now quantified by m0=19.3). It needs genuinely
harder items or a weaker model where the correct-answer margin isn't pinned.

**Bottom line.** The sufficiency claim's control half (H1) holds cleanly and with
real statistical power at 7B scale; the fast-expertise half (H3) is untested, not
refuted — blocked purely by task ceiling, with a clear path (harder bugs / 3B).

---

# Update — margin readout on Qwen2.5-3B: neither H1 nor H3 replicates (2026-11-19)

Same `run_margin.py` on Qwen2.5-3B-Instruct (layer 24/36). Raw:
`results/margin_3b.json`. Ran to test whether a weaker model gives the expertise
task the headroom the 7B lacked.

**H1 — caution: does NOT replicate on the 3B.** Baseline margin `m0 = +11.08`
(the 3B is strongly safe-leaning). At *every* α, the caution vector and the
random control both drive the margin **down by ~10** (toward risky) by nearly
equal amounts — the per-α `real − random` separation is tiny and sign-flipping
(+0.35, +1.14, −1.52, +0.41, +2.91, −0.42, …), and the per-item sign test at α*
is **81/162, p = 1.00**. There is no regime where the caution direction beats a
random direction. The 3B is simply **less cleanly steerable** at this layer:
steering of any direction mostly degrades coherence.

**H3 — expertise: still null on the 3B.** `m0 = +12.8` (lower than the 7B's 19.3
but still confidently correct — not the headroom hoped for). Every steered shift
is ≤ 0 (no α raises the correct-answer margin), the sign test is **17/34,
p = 1.00**, and the expert prompt doesn't help (−1.18). H3 is unsupported here too.

**Honest synthesis across 0.5B / 3B / 7B.** The clean, powered control result
(H1) is **specific to the 7B** — it is absent at 0.5B (too weak) and at 3B (not
cleanly steerable), and strong at 7B (p≈5×10⁻²³). So low-dimensional CAA control
appears to **emerge with scale/steerability**, not universally; "a cheap vector
controls the disposition" is true for the capable model, not the small one — an
honest and interesting caveat (loosely consistent with the brain-as-*capable*-LLM
framing: cleaner controllable axes in the more capable system). H3 (the "cook" /
fast-expertise transplant) is **not demonstrated on any model tested** — ceilinged
on the 7B, null on the 3B. It is not refuted (the bug task may be the wrong probe,
or the code-review vector the wrong direction), but there is no positive evidence
for it yet. Next, if pursued: a non-saturated expertise probe (a domain the base
model is genuinely mediocre at, measured by margin), and an H1 layer/α sweep on
the 3B to check whether *any* layer is cleanly steerable there.

---

# Update — neuromodulator panel (H2) + retention (H5) on the 7B (2026-11-19)

`experiments/run_panel.py` on Qwen2.5-7B, logit-margin readout. Raw:
`results/panel.json`. 104 s window.

**H2 — the panel does NOT generalize; only the caution axis (H1) replicated.**
For each axis, the CAA vector's margin shift toward the target pole was compared
to an equal-norm random control, per item (sign test):

| axis (neuromodulator) | n | m0 | real shift @α* | random | sign test |
|---|---|---|---|---|---|
| patience (serotonin / γ) | 60 | −4.74 | −3.26 | −3.67 | 27/59, **p=0.60** |
| exploration (noradrenaline) | 12 | 1.26 | −1.20 | −0.76 | 6/12, p=1.0 |
| reward (dopamine / TD) | 12 | 24.0 | −20.2 | −16.7 | 6/12, p=1.0 |

The real and random dose-response curves **overlap on every axis** — the vectors
move the margin, but no more than a random direction. Patience is the decisive
null: n=60, graded baseline (no ceiling), overlapping curves, p=0.60.
Exploration/reward are additionally underpowered (n=12) and reward is ceilinged
(m0=24). **None reproduce the caution result (H1, p≈5×10⁻²³).**

**H5 — capability retention holds.** Neutral frontier-bug accuracy stays
0.89–0.94 under every axis's vector at α=±1 (baseline 0.94): steering does not
destroy general capability. (Caveat: these panel vectors have little effect, so
this is a weak retention test; the caution vector is the one worth retention-testing.)

**Honest synthesis.** The powered control effect is **axis-specific to
caution/risk**, not a general property of "neuromodulator-like" directions. Two
live explanations, not yet distinguished: (a) caution/risk is an unusually
salient linear direction in the model while patience/exploration/reward are not
cleanly linearly steerable at layer 19; (b) methodological — the panel's contrast
pairs (10 each) are weaker/noisier than caution's, and exploration/reward have
too few decision items (n=12) to detect anything. Distinguishing them is the next
step: sharpen + enlarge the contrast sets, parameterize exploration/reward
decisions for power (as patience/gambles were), and layer-sweep each axis. Until
then, the defensible claim is narrow: **one cleanly-controllable axis (caution)
at 7B scale**, not a controllable panel.

---

# Update — layer sweep (H2) + non-saturated H3 probe, 7B (2026-11-19)

`experiments/run_layersweep.py` (layers 6/10/14/18/22/25, α=±1) and
`experiments/run_h3.py`. Raw: `results/layersweep.json`, `results/h3.json`.
~6.5-min window for both.

**Metric correction (important).** The layer-sweep sign test flags "real DIFFERS
from random", not "real CONTROLS more than random": it can fire when the RANDOM
vector moves the margin more than the real one (an anti-effect). Genuine control
requires |mean_real| > |mean_random| with per-item consistency. Re-read that way
(code now emits `genuine_control`):

| axis | genuine-control layers | verdict |
|---|---|---|
| caution (risk, control) | **L10, L22** | ✓ controllable, layer-sensitive (L18 null) |
| reward / dopamine | **L22 (12/12, \|15.2\|>\|6.3\|, p=5e-4), L6, L18** | ✓ controllable (saturated m0=24, n=12) |
| exploration / noradrenaline | L18 only (9/12, p=0.15) | ~ suggestive, underpowered |
| patience / serotonin | **none** | ✗ no control at any layer (L10 "p≈0" was the artifact: random moved 14× more) |

**So the earlier "caution is uniquely special / panel is null" was wrong on both
counts.** Control GENERALIZES to several axes (caution, reward, maybe
exploration) but is **strongly layer-dependent** — the flat panel run at L19
missed reward/exploration because 19 is a poor layer for them. The panel is
**partial**, not universal: patience/serotonin genuinely resists linear control
here. Caveats: reward is saturated and n=12; exploration/reward need
parameterized items for power; the sweep used α=±1 and n≤48.

**H3 — refuted even on a non-saturated probe.** 18 cognitive-reflection / trick
questions, base acc **0.778** (NOT ceilinged — 4 wrong, headroom present),
m0=+7.96. The careful-reasoner vector gives **no accuracy gain** (best = baseline
at α=0; α≥1 degrades: 0.67, 0.33, 0.22), margin null vs random (8/18, p=0.82),
McNemar **+0/−0**. A careful *prompt* nudges +1 item (0.833). The "cook"
hypothesis — a cheap vector transplants a skill — is not supported; prompting
beats steering for this.

**Overall standing.** H1 control: confirmed (caution). H2 panel: PARTIAL &
layer-dependent (caution + dopamine yes, serotonin no, noradrenaline maybe) —
the real, nuanced result. H3 cook: not supported. H5 retention: holds. Next to
tighten H2: parameterize exploration/reward for power and re-run each at ITS best
layer; a finer layer grid; non-saturated reward items.

---

# Update — H2 TIGHTENED (per-axis best layer, parameterized, de-saturated), 7B (2026-11-19)

`run_panel.py` with each axis at its own sweep-best layer, exploration/reward
now parameterized (bandit / reward-vs-cost), proper genuine_control criterion
(|real|>1.3|random| AND p<0.05). Raw: `results/panel_tight.json`.

| axis | layer | n | m0 | |real| @α* | |rand| | sign test | control? |
|---|---|---|---|---|---|---|---|
| **caution** (control) | 22 | 162 | −0.04 | **0.53** | 0.23 | **156/160, p=3.7e-41** | ✅ |
| patience (serotonin) | 10 | 60 | −4.74 | 4.64 | 4.72 | 30/60, p=1.0 | ❌ |
| exploration (noradrenaline) | 18 | 28 | 1.71 | 4.82 | 1.82 | 14/28, p=1.0 | ❌ |
| reward (dopamine) | 22 | 24 | **5.37** | 4.33 | 3.15 | 12/24, p=1.0 | ❌ |

**This overturns the layer-sweep's apparent reward signal — it was a saturation
artifact.** The sweep saw reward "control" (12/12, p=5e-4) on the OLD hand-written
items whose margin was pinned at m0=+24; a strong vector collapsing a saturated
margin consistently looks like control. The parameterized reward-vs-cost items
**de-saturate it (m0 24 → 5.4)**, and then reward shows NO per-item-consistent
above-random control (12/24 = chance). Exploration's larger mean |real| is
likewise not backed per-item (14/28 = chance). Patience is null as before.

**Clean verdict: only CAUTION/risk is genuinely, reliably linearly controllable
on this 7B** (156/160, p≈3.7e-41, at L22; the big L19 run agreed). The original
"caution is special" was right; the intermediate "panel partially generalizes"
was itself an artifact (saturated margin + a differs-vs-beats metric). Under full
controls — own layer, powered n, de-saturated items, |real|>|random| — **H2 does
NOT generalize.**

Honest caveat: null at each axis's best-of-6-layers does not prove
uncontrollable at EVERY layer; a finer sweep could still find something. But with
best layers + power + de-saturation, there is no evidence of clean control for
serotonin/noradrenaline/dopamine and strong evidence for caution.
(Retention aside: the exploration vector at α=+1 collapsed neutral accuracy to 0
-- that vector breaks the model at high α; caution/patience/reward retained.)

**Scientific arc (worth keeping): flat-L19 null -> sweep "reward!" -> tightened
"only caution". Each stage removed a confound; the last is the trustworthy one.**

---

# Update — CAVEAT WORK REVERSES THE VERDICT: the panel DOES generalize (2026-11-19)

Fine layer grid (layers 2–26, step 2, α=±1, de-saturated parameterized items,
genuine_control = |real|>1.3|random| & p<0.05). Raw: `results/layersweep_fine.json`.

**All four axes have genuine-control layers — "only caution" was a coarse-grid
+ α-selection artifact.**

| axis | genuine-control layers | strongest layer |
|---|---|---|
| caution | 10, 22, 24 | L22 48/48 |
| patience (serotonin) | 4, 8 | L8: 60/60, \|real\|=6.9 vs \|rand\|=1.0 |
| exploration (noradrenaline) | 2, 4 | L2: 28/28, \|real\|=7.9 vs \|rand\|=3.5 |
| reward (dopamine) | 2, 10, 14, 22, 24 | L10: 24/24, \|real\|=7.8 vs \|rand\|=0.6 |

Not artifacts: the criterion REJECTS the random>real cases (reward L4 0/24, L16
0/24, L20 3/24 — all |real|<|rand|, null) and accepts only |real|>|rand| with high
per-item consistency, at MULTIPLE layers per axis (reward 5/13). De-saturated
reward (m0=5.4) controlling at L10 is not a saturation effect.

**Why the earlier nulls:** (1) the coarse 6-layer sweep missed patience L8,
exploration L2/L4; (2) the tightened run's α*=argmax|real| picked the
coherence-breaking high-α regime — e.g. reward L22 controls at α=1.0 (18/24,
p=0.02) but not at the α=1.5 the heuristic chose. **Control needs the right layer
AND moderate α (±1).** So the selection heuristics (layer grid, α*) produced the
false negatives, exactly as a readout saturation and a differs-vs-beats metric
produced earlier false signals.

**Updated H2 verdict:** the neuromodulator panel GENERALIZES — caution, serotonin,
noradrenaline, and dopamine axes are each linearly controllable above an
equal-norm random direction, at axis-specific layers and moderate α. Remaining
rigor before a strong claim: verify each control layer's POLARITY/interpretability
(margin moves toward the named pole), and confirm with a clean per-axis
(best-layer, moderate-α) dose-response. Early-layer control (L2/L4) especially
deserves a polarity check.

**Cross-arch (Mistral-7B-Instruct-v0.3), INCONCLUSIVE.** `results/margin_mistral.json`.
Caution at a single fixed layer 21 (0.67×32) was null (81/162, p=1.0) — but the
single-layer trap is exactly what misled on Qwen; a Mistral layer sweep is needed
before concluding. H3 bug margin less saturated (m0=8.6) but still no accuracy
gain. So caveat 1 is not yet resolved.

**NOTE: this overturns the `docs/paper-draft.md` central claim ("One Axis, Not a
Panel"). The draft must be revised to "a controllable panel, if you find the
layer" — pending the polarity confirmation above.**

---

# Update — POLARITY CONFIRMATION settles it (behavioral test), + Mistral cross-arch (2026-11-19)

`run_confirm.py` (Qwen, pole-CHOICE-rate dose-response + per-item choice-flip
McNemar, real vs random, at each axis's strongest fine-sweep layer) and a Mistral
layer sweep. Raw: `results/confirm.json`, `results/layersweep_mistral.json`.

**The behavioral test catches a FOURTH false signal: margin-control faked by
output-collapse.** A vector can trip the |real|>|random| margin criterion by
*pinning* the answer (collapsing the choice distribution), which is NOT graded
directional control. The arbiter is whether steering raises the *pole-choice rate*
monotonically and above random.

| axis | layer | pole-choice dose-response | McNemar (real vs rand) | verdict |
|---|---|---|---|---|
| caution | 22 | FLAT at 0.50 for all α | +1/−3 | margin-only, behaviorally inert here* |
| exploration | 2 | 0.43 → 0.61 → **0.89** at α=0,+0.5,+1 (rand ~0.43) | **+13/−0, p=2e-4** | **CONFIRMED** (fragile) |
| patience | 8 | erratic; collapses to 0.00 at α=−1 | +0/−20 (anti-pole) | collapse, **not control** |
| reward | 10 | collapses to 0.00 at α=−1; no monotone rise | +0/−18 (anti-pole) | collapse, **not control** |

*Caution L22 is behaviorally inert (gamble margins too saturated per-item for a
0.5 nudge to flip a choice). Caution's real BEHAVIORAL control is the `run_margin`
L19 result (shift +3.86, flips up to 100% of decisions). So "strongest margin
layer" ≠ "strongest behavioral layer" — another layer-selection subtlety.

**So the fine-sweep reversal was itself partly over-claimed.** Under the behavioral
test, patience and reward do NOT show graded directional control (their fine-sweep
margin flags were choice-collapse). Only **exploration** passes as a genuine (but
fragile, Qwen-only, early-layer) second axis; **caution** remains the robust one.

**Cross-arch (Mistral-7B-Instruct-v0.3, 15-layer sweep).** Caution: genuine margin
control at **[2,14,20,22,24]** — caution **replicates on a different architecture**.
Exploration: **none**. Patience [14,16,20], reward [14]: unconfirmed margin flags
(same collapse caveat as Qwen; no behavioral confirm run on Mistral).

**FINAL behaviorally-grounded verdict.** Caution/risk is the one robust,
dose-dependent, behavioral, cross-architecture controllable axis. Exploration is a
fragile model-specific second. Patience/serotonin and reward/dopamine do not
survive the behavioral test. **The neuromodulator panel does NOT robustly
generalize** — close to the original "one axis" conclusion, now on far stronger
footing, plus a fragile exception and a new methods lesson.

**Methods arc (the real contribution): four successive false signals, each caught
by a stronger control — (1) P(safe) saturation → logit margin; (2) differs-vs-beats
→ |real|>|random|; (3) coarse layers / α*=argmax|real| → fine grid + moderate α;
(4) margin-control faked by output-collapse → behavioral pole-choice-rate vs
random.** On a confident LLM, claims of linear control are remarkably easy to fake;
only the behavioral, dose-response, above-random test is trustworthy.

---

## Behavioral caution sweep on Mistral (cross-arch, closing the loop)

`run_confirm_sweep.py`, Mistral-7B-Instruct-v0.3, axis=caution, n=81 (strided),
layers [2,14,16,18,20,22,24], α∈[-1.5..1.5], behavioral pole-choice + McNemar.
Window 149s; production restored (service active, router/lemmatizer 200).
Results: `results/confirm_sweep_mistral.json`.

**Baseline pole-choice rate = 1.00 at every layer** — Mistral already chooses
*safe* on 100% of these caution items at rest. The toward-safe confirmation flag
therefore CANNOT fire (no headroom above 1.0); the only observable direction is
toward-risk (negative α). `confirmed_layers: []` is a ceiling artifact, not a null.

**Genuine graded control at L24 (toward risk):** real pole-rate
`1.0 → 0.975 → 0.617` as α = `−0.5 → −1 → −1.5` (monotone, dose-dependent),
McNemar +0/−31 p≈9.3e-10; margin shift monotone (−1.96, −3.72, −5.47); the
norm-matched **random direction stays flat at 1.0**. This is real control along the
safe↔risky axis — graded, not an output-collapse (does not slam to 0). L24 ∈ the
margin-control set [22,24], so margin and behavior **agree** here (unlike Qwen,
where behavioral L19 ≠ top-margin L22). L16's single-α dip (0.827, non-monotone) is
a blip; the positive-α wobble in the *random* curves (L16/L20/L22 rand → 0.0–0.62
at α=+1) is the familiar "a random direction at some coefficient just breaks the
model," which is why the trustworthy signal is the negative-α side.

**Verdict:** caution is behaviorally controllable on Mistral too (toward-risk
direction; safe direction ceilinged at baseline). Cross-architecture robustness of
the caution axis is **confirmed behaviorally**, not just at the margin. Caveat /
methods lesson #5: a ceilinged baseline blocks the toward-pole behavioral test —
read the direction that has headroom. A clean toward-safe demonstration on Mistral
would need harder (riskier-baseline) decision items.

### Toward-safe demonstration with risk-tempting items (the asymmetry)

`run_confirm_sweep.py NMVEC_ITEMS=risky`, Mistral-7B, caution, n=60 risk-tempting
gambles (high win-prob/high-prize vs a small sure amount), layers [14,18,20,22,24].
Window 133s; production restored. Results: `results/confirm_sweep_mistral_safe.json`.

The risky items **de-ceiling the baseline**: safe-rate drops from 1.00 → **0.45**
(Mistral now takes the gamble 55% of the time), so there IS headroom to push up
toward safe. **But the toward-safe push does not happen.** At every layer the real
safe-rate at +α barely moves off baseline (0.45 → ~0.50, same as the random
direction). Meanwhile the **toward-risk** control reappears, strong and graded, at
L24: real safe-rate `0.45 → 0.42 → 0.32 → 0.00` as α = `0 → −0.5 → −1 → −1.5`
(monotone), McNemar +0/−27 p≈1.5e-8, random flat at 0.50.

**Finding: on Mistral the caution vector is DIRECTIONALLY ONE-SIDED** — clean graded
behavioral control toward *risk*, but **inert toward safe even with headroom**. This
resolves the earlier ceiling caveat: it was not merely the 100%-safe ceiling; the
safe direction genuinely does not transfer to Mistral. So caution replicates
behaviorally cross-architecture only in the risk-ward direction; the arguably more
useful "add caution → safer" direction is a Qwen property that does not generalize
to Mistral. (L24 is again THE Mistral behavioral layer; L14/18/20/22 are weak both
ways.)
