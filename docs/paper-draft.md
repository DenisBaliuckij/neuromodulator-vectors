# One Axis, Not a Panel: A Behaviorally-Grounded Sufficiency Test of the Neuromodulator-Vector Hypothesis in Frozen LLMs

*Draft — 2026-11-19. Companion data and code: `DenisBaliuckij/neuromodulator-vectors`; raw results in `RESULTS.md` and `results/*.json`.*

## Abstract

A popular analogy holds that a large language model (LLM) is to artificial
cognition what the cortex is to biological cognition, and that the brain's
*neuromodulators* — dopamine, serotonin, noradrenaline, acetylcholine — are the
low-dimensional "control knobs" that set its mode of thought. If so, one should
be able to (a) reproduce neuromodulator-like cognitive shifts in a *frozen* LLM
by adding a few cheaply-computed control vectors to its residual stream, and
(b) transplant an acquired skill the same way, in minutes rather than the years a
human needs. We turn this into a falsifiable **sufficiency test** and run it on
Qwen2.5 (0.5B / 3B / 7B), with cross-architecture checks on Mistral-7B, using
Contrastive Activation Addition (CAA) vectors. Our central finding is as much
about *measurement* as about neuromodulators: **on a confident instruction-tuned
model, a steering vector can move every plausible numeric readout of a
disposition without changing a single decision the model actually makes**, and
only a *behavioral* readout — the rate at which the model picks the target option
— separates genuine graded control from an output-collapse artifact that merely
looks like control. We report four things. First, a **methodological result**: we
document four successive, independent confounds — probability saturation,
a differs-vs-beats metric, a too-coarse layer grid, and margin-control faked by
output-collapse — each of which produced a *false* conclusion (twice positive,
twice negative) that the next control reversed. Second, a **robust positive**: one
axis, risk/caution, is linearly, dose-dependently, and *behaviorally*
controllable at 7B (choices flip in up to 100% of items), is absent at 0.5B/3B
(it emerges with scale), and **replicates behaviorally on Mistral-7B** (toward
risk; the toward-safe direction is Qwen-specific). Third, a **fragile
positive**: noradrenaline/exploration is genuinely, behaviorally steerable on
Qwen-7B (explore rate 0.43 → 0.89 under steering, McNemar +13/−0, *p* = 2 × 10⁻⁴)
but only in a narrow coefficient range and **does not transfer to Mistral**.
Fourth, **two clean negatives**: serotonin/patience and dopamine/reward survive
neither the behavioral test (each *collapses* choices *against* its own pole:
McNemar +0/−20 and +0/−18) nor the skill-transplant probe. The neuromodulator
*panel* does not generalize; the disciplined negative, and the measurement
protocol that earned it, are the contribution.

## 1. Introduction

The hypothesis we test originates from a strong intuition: that human thought is
the behavior of a predictive, next-state-estimating network much like an LLM, and
that what makes a given person's thinking *run a certain way* — cautious,
impulsive, exploratory, reward-driven — is set by a handful of slow, diffuse
neuromodulatory signals rather than by rewiring the network. The computational
payoff, if true, is large: a disposition or an expertise that costs a human years
of experience to acquire would correspond to a *low-dimensional vector* that can
be estimated from a little contrastive data and added at inference time.

The literal claim ("the brain *is* an LLM") is not falsifiable, so we restate it
as a **sufficiency claim** with testable consequences:

> **S.** A few low-dimensional, cheaply-computed control vectors suffice to move a
> *frozen* LLM along the same cognitive axes that neuromodulators move human
> cognition (dose-dependently and compositionally), and to transplant a skill with
> no weight update.

From **S** we derive five hypotheses (H1–H5, Section 3) and test them. The
headline, stated up front, is that answering **S** honestly turned out to be a
*measurement* problem as much as a neuroscience one. Four times over, a reasonable
readout said something that a stricter readout then overturned:

1. **Probability saturates.** Forced-choice *probability* collapses to 0/1 on a
   confident model and tracks answer-letter position, not the decision → use the
   **pre-softmax logit margin**.
2. **"Differs from random" is not "beats random."** A per-item sign test fires when
   the *random* direction moves the margin more than the real one → require
   **|Δm_real| > 1.3·|Δm_random|** (genuine control).
3. **Coarse layers hide / fake control.** A six-layer grid with α* chosen by
   argmax|Δm_real| mislabels axes → use a **fine layer grid at moderate α**.
4. **The margin itself can be faked.** A vector can shift the margin by *pinning the
   output onto one answer* rather than by graded steering; the margin cannot tell
   the two apart → use a **behavioral pole-choice rate** and per-item choice flips
   versus random.

Confound (1) manufactured a false *null* for caution; (2) and (3) manufactured
false *positives* for the panel; (4) manufactured a false positive for
*patience and reward* that only decisions could expose. Our contributions:

1. **A four-stage measurement protocol (Sections 4.2, 4.3, 4.6)** for claims of
   linear control on confident LLMs, each stage justified by a false result it
   caught.
2. **One robust control axis (Section 4.1):** caution/risk — behavioral,
   dose-dependent, scale-emergent, cross-architecture.
3. **One fragile axis and two clean negatives (Sections 4.3, 4.6):** exploration
   steers but only narrowly and only on Qwen; patience and reward do not steer at
   all under a behavioral test; skill does not transplant (Section 4.4).

We view the single robust positive, the fragile exception, and the rigor of the
negatives — not a sweeping confirmation — as the actual scientific content.

## 2. Background and Related Work

**Predictive brains and next-token models.** Predictive-processing accounts cast
the cortex as a hierarchical prediction machine that continually minimizes
prediction error (Clark, 2013; Friston, 2010). An autoregressive LLM, trained to
predict the next token, is a concrete artifact in the same family; this parallel
is what makes the neuromodulator analogy tempting.

**Neuromodulators as meta-parameters.** Doya (2002), "Metalearning and
Neuromodulation," proposes that the classical neuromodulators implement the
*meta-parameters of reinforcement learning*: dopamine ≈ the temporal-difference
error / reward signal, serotonin ≈ the temporal discount factor γ (patience),
noradrenaline ≈ the inverse temperature / exploration, acetylcholine ≈ the
learning rate / memory-update gain. This map gives the "panel" its axes and is the
target of our H2.

**Linear control of LLM behavior.** Representation Engineering (Zou et al., 2023,
arXiv:2310.01405) shows that high-level concepts and dispositions correspond to
*linear directions* in the residual stream. Contrastive Activation Addition
(Rimsky et al., ACL 2024, arXiv:2312.06681) extracts such a direction as the
mean difference of residual activations between contrastive (positive vs negative)
examples and *adds* it at inference to steer behavior. Persona Vectors (Anthropic,
arXiv:2507.21509) demonstrate the same for stable persona traits. Our method is
CAA; our question is which of Doya's axes behave like RepE's steerable directions —
and, as it turns out, *how to tell*.

## 3. Method

**Vectors.** For an axis with contrastive answer pairs {(x⁺ᵢ, x⁻ᵢ)}, the CAA
vector at layer ℓ is vℓ = mean_i hℓ(x⁺ᵢ) − mean_i hℓ(x⁻ᵢ), where hℓ is the
last-token residual activation at layer ℓ. We rescale v to the mean activation
norm at ℓ and inject s·v̂ (unit v̂, coefficient s = α) at every position via a
forward hook on the ℓ-th block. (Lesson: a *uniform* vector is cancelled by the
final LayerNorm/RMSNorm mean-subtraction; CAA directions are non-uniform and
survive.)

**Margin readout.** Each test item is a forced choice between option letters. We
read the *pre-softmax logit* of each letter as the next token. For a decision we
track the **margin** m = logit(target pole) − logit(other); for a multiple-choice
item, m = logit(correct) − max logit(distractors). Steering is summarized by the
**margin shift** Δm(α) = m(α) − m(0). (See Section 4.2 for why probability is the
wrong readout.)

**Behavioral readout (pole-choice rate).** The margin is necessary but, we find,
not sufficient (Section 4.6). We therefore also track the **pole-choice rate**:
the fraction of items where the model actually *chooses* the target pole
(argmax over option letters = the target letter). A genuine control vector must
push this rate toward the named pole, *monotonically*, and *more than* an
equal-norm random direction. We test the per-item choice flips (base → steered)
with **McNemar's test** (exact binomial on gained−lost) for both the real vector
and random. This is the strongest, most interpretable arbiter, because it catches
a vector that raises |Δm| by *collapsing* the output onto one answer rather than
by graded steering — the two are indistinguishable to the margin but opposite in
behavior.

**Controls and statistics.** Each steering vector is compared against (i) an
**equal-norm random direction** and (ii) a natural-language **prompt** asking for
the same disposition. **Genuine control** (margin level) requires both a
significant per-item sign test of (Δm_real − Δm_random) and |Δm_real| >
1.3·|Δm_random|. **Polarity confirmed** (behavioral level) requires McNemar
*p* < 0.05, (gained − lost)_real > (gained − lost)_random, and the margin
superiority to hold at the same coefficient. The target option's letter is
balanced across positions so letter bias cancels.

**Hypotheses.**
- **H1 (dose-response / linear control):** a CAA vector moves the target margin
  *and the pole-choice rate* monotonically with α, above the random control.
- **H2 (Doya panel):** H1 holds for each of serotonin/patience,
  noradrenaline/exploration, dopamine/reward, not only caution.
- **H3 (fast expertise / "the cook"):** an "expert" vector raises accuracy on a
  task requiring expertise, above random and above a prompt.
- **H5 (capability retention + compositionality):** steering one axis does not
  destroy general capability.

(H4, human-likeness, is left to future work.)

**Models and compute.** Qwen2.5-Instruct at 0.5B / 3B / 7B, with
cross-architecture replication on Mistral-7B-Instruct-v0.3. The 7B runs used an
RTX 5090 (PyTorch cu128, Blackwell sm_120) in short windows; everything is
reproducible from the repo (`experiments/run_*.py`).

## 4. Experiments and Results

### 4.1 H1 — Control of the caution/risk axis: behavioral, scale-emergent, cross-architecture

On a balanced set of risk decisions, the caution vector drives the safe-vs-risky
logit margin monotonically with α and far beyond a random direction, and — the
part that matters — it **flips actual decisions**. On Qwen2.5-7B at the behavioral
layer (L19, n = 162, baseline margin ≈ 0), the vector shifts the margin by
**+3.86** at α = −1 versus **+0.70** for the random control (per-item sign test
**141/162, p ≈ 5.08 × 10⁻²³**) and moves the chosen option in up to **100%** of
items under modest α. The caution *prompt* also works, but the vector's control is
cleaner and graded.

The effect is **scale-dependent**. At 0.5B the signal is weak and non-monotone
(+5.6 pp at best); at 3B it is absent — real and random directions collapse the
margin by nearly equal amounts (81/162, p = 1.0). So H1 holds as an **emergent
property of the larger, more steerable model**, not universally.

It is also **cross-architectural**, at both the margin *and the behavioral* level.
A full layer sweep on Mistral-7B-Instruct-v0.3 finds genuine margin-control at
**layers 2, 14, 20, 22, 24** (e.g. L2: |Δm_real| = 5.34 vs |Δm_random| = 3.92,
48/48, p = 7.11 × 10⁻¹⁵). (A single mid-network layer, L21, is null — 81/162,
p = 1.0 — underlining that the controllable layer is specific, not generic.) A
behavioral sweep on Mistral confirms the vector **flips real decisions**: at L24
the pole-choice rate moves monotonically with coefficient (1.00 → 0.98 → 0.62 as
α = −0.5 → −1 → −1.5; McNemar +0/−31, p ≈ 9 × 10⁻¹⁰) while a norm-matched random
direction stays flat at 1.00. Two wrinkles. First, an instance of the saturation
theme (§4.2): Mistral's baseline is **ceilinged** — it already picks *safe* on 100%
of these items — so on them the only observable direction is *toward risk*
(negative α). Second, and more interesting: re-running on **risk-tempting** items
that de-ceiling the baseline (safe-rate 1.00 → 0.45, n = 60) gives a clear headroom
to push *toward safe*, **and the vector does not take it** — at +α the safe-rate
barely moves off baseline (≈ 0.50, like random) at every layer, while the
toward-risk control reappears strong and graded at L24 (0.45 → 0.00 as α → −1.5,
McNemar +0/−27). So Mistral's caution vector is **directionally one-sided**: graded
behavioral control toward risk, but inert toward safe even with headroom. The
control is graded (not an output-collapse), and its behavioral layer (L24)
coincides with a top margin layer, unlike Qwen. Caution is thus the one axis whose
behavioral control we observe in *both* model families — with the caveat that the
cross-model replication is one-directional on Mistral (risk-ward); the "add caution
→ safer" direction is a Qwen property that does not transfer.

### 4.2 A readout correction (first confound: probability saturation)

Our first instinct was to measure P(safe), the softmax probability of the safe
option. On the 7B this fails twice over. Sweeping 162 risk decisions whose
economics are graded *by construction* (gambles swept around the risk-neutral
indifference point) yields a perfectly **bimodal** P(safe) histogram — 81 items
at ≈ 0 and 81 at ≈ 1, **nothing in between** — and the 81/81 split is exactly the
answer-letter balance. Two effects: **saturation** (a decisive model, told to pick
A or B, collapses the softmax onto one letter regardless of how close the choice
is) and **position bias** (it favors letter A, so P(safe) tracks *which letter is
safe*, not the decision). The **logit margin** is graded where the probability is
pinned (baseline margin ≈ −0.04, not 0/1), and its *shift* under steering cancels
the constant position offset. Every margin-level result in this paper uses it; the
saturated probability would have reported H1 as a null.

### 4.3 H2 — The panel does not generalize: four stages of removing confounds

We tested serotonin/patience, noradrenaline/exploration, dopamine/reward against
caution as a positive control, through stages that each removed a confound and
*reversed the previous conclusion* — twice toward the panel, twice away from it.

**Stage 1 — flat layer (L ≈ 19), hand-written items.** All three panel axes came
back null (patience, the well-powered one, 27/59, p = 0.60). *Provisional verdict:
only caution.*

**Stage 2 — coarse six-layer sweep, α = ±1.** This appeared to *rescue* the panel:
dopamine/reward showed "control" at layer 22 (12/12, p = 5 × 10⁻⁴). But the reward
items had a **saturated** baseline margin (m₀ = +24): a strong vector collapsing a
pinned margin consistently is indistinguishable from control under a
*differs-from-random* test. We also found the sign test alone mislabels patience at
layer 10 (p ≈ 0) — there the *random* vector moved the margin 14× more than the
real one (an anti-effect). Both motivate the **genuine-control** criterion
(|Δm_real| > 1.3·|Δm_random|; **second confound**). *Reversed verdict: reward is
controllable.*

**Stage 3 — best layer per axis, parameterized, de-saturated, genuine-control
criterion.** Exploration is reparameterized as a bandit sweep (n = 28) and reward
as a reward-vs-cost sweep that **de-saturates** it (m₀: 24 → 5.4, n = 24). The
de-saturated reward task **erases** the stage-2 reward signal (12/24 = chance): it
*was* a saturation artifact. Under these controls, only caution shows margin
control. *Re-reversed verdict: only caution.*

**Stage 4 — fine layer grid (13 layers), moderate α (third confound).** Choosing
a single layer by argmax|Δm_real| had, we realized, under-sampled the network. A
finer sweep appeared to *revive the panel once more*: genuine margin-control layers
now exist for **every** axis — caution [10, 22, 24], patience [4, 8], exploration
[2, 4], reward [2, 10, 14, 22, 24]. Taken at face value this says the panel *is*
controllable, just at axis-specific layers that a coarse grid missed. *Reversed
verdict again: panel generalizes at the right layer.*

Stage 4's reversal is seductive and, as Section 4.6 shows, wrong: the margin it
trusts can be moved without moving a decision. Resolving it required a readout the
margin cannot fake.

### 4.4 H3 — No fast skill-transplant, even with headroom

The original expertise probe (spotting subtle code bugs) was **ceilinged**: the
7B's correct-answer margin was pinned at m₀ = +19.3 (and +12.8 on the 3B), so
there was no room for a vector to help, and none did. We therefore built a
**non-saturated** probe: cognitive-reflection / trick questions where the model
has the latent ability but defaults to the intuitive-wrong answer, with the
correct letter balanced across A–D. Here the base model is genuinely mediocre
(accuracy 0.778, 4 of 18 wrong — real headroom), yet a "careful-expert-reasoner"
vector delivers **no accuracy gain** (best α = baseline; higher α degrades),
a null margin shift vs random (8/18, p = 0.82), and **McNemar +0/−0**. A careful
*prompt* nudges accuracy by one item. The "compute expertise in hours via a
vector" claim is not supported; prompting beats steering here.

### 4.5 H5 — Capability retention

Steering the caution, patience, and reward vectors at α = ±1 leaves accuracy on a
neutral task (bug-spotting) within 0.83–0.94 of a 0.94 baseline: steering one
disposition does not wreck general capability. One exception: the exploration
vector at α = +1 collapses neutral accuracy to 0 — a reminder that a given
direction at a given coefficient can simply break the model, and that retention
must be checked per vector. (This same fragility reappears behaviorally in 4.6.)

### 4.6 The behavioral test (fourth confound): the arbiter

Stage 4 left four axes with "genuine margin-control" layers. We confronted each
with the behavioral readout: at its strongest control layer, does the vector push
the model to actually *choose* the target pole, monotonically and beyond random?
The answer reorganizes the whole picture.

| axis | layer | base pole-rate | α* | real rate | rand rate | McNemar (real) | verdict |
|---|---|---|---|---|---|---|---|
| exploration (noradrenaline) | 2 | 0.43 | +1.0 | **0.89** | 0.43 | **+13/−0, p = 2.4e-4** | **confirmed (fragile)** |
| caution (risk) | 22 | 0.50 | +1.5 | 0.49 | 0.50 | +1/−3, p = 0.63 | inert *at L22* (control is at L19, §4.1) |
| patience (serotonin) | 8 | 0.33 | −1.0 | **0.00** | 0.42 | +0/−20, p = 1.9e-6 | **output-collapse (refuted)** |
| reward (dopamine) | 10 | 0.75 | −1.0 | **0.00** | 1.00 | +0/−18, p = 7.6e-6 | **output-collapse (refuted)** |

Three readings, each of which the margin alone got wrong:

- **Patience and reward are output-collapse, not control.** Their stage-4 margin
  signals came from the vector *pinning* the answer: at α = −1 the pole-choice rate
  goes to **0%** — the model abandons the named pole entirely — and the choice
  flips are all *against* the pole (McNemar +0/−20, +0/−18), non-monotone. A large
  |Δm| produced by crushing the output onto the opposite letter is exactly what the
  genuine-control criterion *cannot* catch and the behavioral test does. These are
  clean negatives.
- **Exploration is genuinely steerable, but fragile.** At L2, α = +1, the
  explore-rate climbs 0.43 → 0.89 while random stays flat (+13/−0, p = 2.4 × 10⁻⁴):
  real, directional, behavioral control — the one panel axis to pass. But it holds
  only in a narrow positive-α band (it breaks, à la §4.5, outside it) and, crucially,
  **does not replicate on Mistral** (full sweep: zero genuine-control layers). It is
  a model-specific second axis, not a general one.
- **Strongest-margin layer ≠ strongest-behavioral layer.** Caution's best *margin*
  layer (L22) is behaviorally *inert* — base pole-rate is already 0.50 and the
  margin there sits in a regime where a nudge does not cross the decision boundary.
  Caution's genuine *behavioral* control is at L19 (§4.1), where choices flip. This
  is the fourth confound turned on the positive control itself: even for the axis
  that works, picking the layer by margin would have mismeasured it.

Cross-architecture, the behavioral picture is consistent with caution-as-robust:
Mistral shows caution margin-control at five layers and **no** exploration control
at any layer. Mistral's scattered patience/reward margin "hits" (layers 14/16/20
and 14) are precisely the margin-only signal that the Qwen behavioral test
unmasked as collapse, so we do not credit them without behavioral confirmation.

## 5. Discussion

The sufficiency claim **S** is *partly* vindicated and *mostly* not, and the shape
of the partial vindication is specific. **One** of Doya's axes — risk/caution —
behaves exactly as the linear-control literature predicts: a direction estimated
from a dozen contrastive pairs controls the disposition dose-dependently, flips
real decisions, far beyond a norm-matched random direction, with large power, and
replicates across two model families. **A second** — noradrenaline/exploration —
is genuinely steerable but only on one model and only in a narrow coefficient band:
a real effect too fragile to call a control knob. The remaining two —
serotonin/patience and dopamine/reward — do not steer at all under a behavioral
test; their every apparent success was an artifact.

The instructive part is *how many artifacts there were, and in which direction each
pointed.* Four independent confounds, two of them manufacturing false positives for
the panel and two manufacturing false negatives (one for caution, one — the L22
inertness — for caution again), and the conclusion reversed at every stage until
the behavioral readout. We take three lessons. (i) **Steerability is axis- and
layer-specific**, not a generic property of "neuromodulator-like" directions;
caution may simply be an unusually salient linear axis in instruction-tuned models,
plausibly because RLHF shapes risk and safety behavior heavily. (ii) **On confident
models, numeric readouts of control are easy to fake** — probability by saturation,
and the margin itself by output-collapse — so a *behavioral* readout (does a
decision change?) and superiority over a norm-matched random direction are not
optional. (iii) **"Found the controllable layer" is a claim a margin cannot
support**: the fine-grid revival in stage 4 was true of the margin and false of the
behavior.

The expertise negative is cleaner and points the same way: on a task with genuine
headroom, a disposition vector did not inject skill (McNemar +0/−0), and a prompt
that elicits latent deliberation did at least as well. Steering changes *stance*,
not *knowledge or procedure*.

## 6. Limitations and Threats to Validity

- **Two model families.** Caution replicates on Qwen2.5 and Mistral-7B;
  exploration does not. Broader architectural coverage would sharpen "robust vs
  fragile vs absent."
- **Directional asymmetry on Mistral.** Caution's cross-arch behavioral control is
  confirmed, but one-sided: graded toward risk, inert toward safe even on
  risk-tempting items with headroom (§4.1). Why the "add caution" direction fails on
  Mistral while it works on Qwen — vector orientation, a representational ceiling on
  caution, or evidence-amplification that can only ride the economic gradient toward
  risk — is unresolved and mechanistically interesting. We also have not run the
  *behavioral* test on Mistral for patience/reward (we expect null, given Qwen).
- **Forced-choice proxy.** Even the pole-choice rate is a forced choice between
  option letters, not open-ended behavior; a vector could shift free generation in
  ways a two-option decision misses.
- **Fragility of exploration.** We characterize exploration's narrow working band
  qualitatively; a systematic map of its (layer × α) region of control is future
  work.
- **Compositionality (part of H5) and human-likeness (H4)** are untested.

## 7. Conclusion

Testing the neuromodulator-vector hypothesis as a sufficiency claim on frozen LLMs,
we find **one** robust, dose-dependent, behavioral, cross-architecture controllable
axis (risk/caution), **one** genuine but fragile, model-specific axis
(noradrenaline/exploration), and **no** control of serotonin/patience or
dopamine/reward and **no** fast skill-transplant. The neuromodulator *panel* does
not generalize. The most transferable output is methodological: claims of linear
control on confident LLMs must clear four bars — measure the logit margin, not the
option probability; demand superiority over a norm-matched random direction, not
mere difference; sweep layers finely at moderate coefficients; and, decisively,
confirm that *decisions change* with a behavioral readout rather than trusting the
margin, which a vector can move by collapsing the output. Each bar, omitted,
produced a false result here before it was corrected — twice positive, twice
negative — and only the fully-controlled, behaviorally-grounded stage is
trustworthy.

## References

- Doya, K. (2002). *Metalearning and neuromodulation.* Neural Networks 15(4–6).
- Zou, A. et al. (2023). *Representation Engineering: A Top-Down Approach to AI
  Transparency.* arXiv:2310.01405.
- Rimsky, N. et al. (2024). *Steering Llama 2 via Contrastive Activation
  Addition.* ACL 2024; arXiv:2312.06681.
- Anthropic (2025). *Persona Vectors.* arXiv:2507.21509.
- Clark, A. (2013). *Whatever next? Predictive brains, situated agents, and the
  future of cognitive science.* Behavioral and Brain Sciences 36(3).
- Friston, K. (2010). *The free-energy principle: a unified brain theory?* Nature
  Reviews Neuroscience 11(2).

## Appendix A — Reproducibility

Code: `DenisBaliuckij/neuromodulator-vectors`. Key experiments:
`run_min_experiment.py` / `layer_sweep.py` (0.5B proof-of-mechanism),
`run_margin.py` (H1 at 7B/3B/Mistral, margin readout), `run_graded.py` (the
saturation diagnosis), `run_panel.py` (H2, per-axis layers, genuine-control),
`run_layersweep.py` (per-axis layer diagnostic; Qwen fine grid and Mistral sweep),
`run_h3.py` (non-saturated expertise probe), `run_confirm.py` (the behavioral
pole-choice confirmation that is the paper's arbiter), `run_confirm_sweep.py` (the
behavioral layer sweep for one axis, used for caution's cross-arch confirmation).
Raw outputs: `results/*.json` — including `confirm.json` (behavioral),
`layersweep_fine.json` (Qwen fine grid), `layersweep_mistral.json`,
`margin_mistral.json`, `confirm_sweep_mistral.json` and
`confirm_sweep_mistral_safe.json` (cross-architecture; the latter the risk-tempting
toward-safe probe). Full chronological log with every statistic: `RESULTS.md`.

## Appendix B — The arc, as a cautionary table

| stage | readout | what it said about the panel | the confound it still had |
|---|---|---|---|
| 1. flat layer 19, hand items | margin | null (only caution) | wrong layer; saturated reward; differs≠beats |
| 2. 6-layer sweep, α = ±1 | margin + sign test | "reward (dopamine) is controllable!" | saturated reward margin; differs≠beats |
| 3. best layer, de-saturated, \|real\|>1.3\|rand\| | margin + genuine-control | only caution | argmax-layer / coarse grid |
| 4. fine 13-layer grid, moderate α | margin + genuine-control | "all four controllable at axis-specific layers!" | **margin faked by output-collapse** |
| 5. behavioral pole-choice vs random | **choice flips (McNemar)** | **caution robust; exploration fragile, Qwen-only; patience & reward refuted** | — (the trustworthy stage) |

Four reversals, four confounds. Twice the panel looked real (stages 2, 4) and twice
it looked dead (stages 1, 3); only a readout of *decisions*, not of the margin that
precedes them, settled which.
