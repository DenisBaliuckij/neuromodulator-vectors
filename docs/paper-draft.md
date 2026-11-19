# One Axis, Not a Panel: A Sufficiency Test of the Neuromodulator-Vector Hypothesis in a Frozen LLM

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
Qwen2.5 (0.5B / 3B / 7B) using Contrastive Activation Addition (CAA) vectors and
a deterministic forced-choice readout. We report three things. First, a
**methodological result**: on a confident instruction-tuned model, the obvious
readout — the probability of the target option — *saturates to 0/1 and is
contaminated by answer-letter position*, which manufactures both false negatives
and false positives; the **pre-softmax logit margin** is the correct, graded
readout. Second, a **positive result**: a single CAA vector exerts clean,
powered, dose-dependent control over one axis — risk/caution — on the 7B
(per-item sign test 156/160, *p* ≈ 1.6 × 10⁻¹²), far beyond an equal-norm random
direction; the effect is absent at 0.5B and 3B, i.e. it *emerges with scale*.
Third, a set of **negative results** that survived deliberate attempts to rescue
them: the control does **not** generalize into a neuromodulator *panel*
(serotonin/patience, noradrenaline/exploration, dopamine/reward all show no
reliable above-random control, each at its own best layer, with de-saturated and
powered item sets), and a "careful-expert" vector does **not** transplant skill
even on a non-saturated reasoning task where headroom exists (McNemar +0/−0). We
document the full arc — including an intermediate "reward is controllable" signal
that we traced to a saturation artifact and retracted — because each stage of
removing a confound changed the conclusion, and only the fully-controlled stage
is trustworthy.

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

From **S** we derive five hypotheses (H1–H5, Section 3) and test them. Our
contributions:

1. **A readout correction (Section 4.2).** Forced-choice *probability* is the
   wrong instrument for a confident model; the logit margin is the right one. This
   is not a detail — it flips results in both directions.
2. **One confirmed control axis (Section 4.1).** Caution/risk is linearly and
   dose-dependently controllable at 7B, with a large, powered effect and a clean
   null at smaller scales.
3. **Honest negatives (Sections 4.3–4.4).** The neuromodulator *panel* does not
   generalize, and fast skill-transplant does not occur, under controls strong
   enough to have exposed two false positives along the way.

We view the single positive plus the rigor of the negatives — not a sweeping
confirmation — as the actual scientific content.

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
CAA; our question is which of Doya's axes behave like RepE's steerable directions.

## 3. Method

**Vectors.** For an axis with contrastive answer pairs {(x⁺ᵢ, x⁻ᵢ)}, the CAA
vector at layer ℓ is vℓ = mean_i hℓ(x⁺ᵢ) − mean_i hℓ(x⁻ᵢ), where hℓ is the
last-token residual activation at layer ℓ. We rescale v to the mean activation
norm at ℓ and inject s·v̂ (unit v̂, coefficient s = α) at every position via a
forward hook on the ℓ-th block. (Lesson: a *uniform* vector is cancelled by the
final LayerNorm/RMSNorm mean-subtraction; CAA directions are non-uniform and
survive.)

**Readout.** Each test item is a forced choice between option letters. We read the
*pre-softmax logit* of each letter as the next token. For a decision we track the
**margin** m = logit(target pole) − logit(other); for a multiple-choice item,
m = logit(correct) − max logit(distractors). Steering is summarized by the
**margin shift** Δm(α) = m(α) − m(0). (See Section 4.2 for why probability is the
wrong readout.)

**Controls and statistics.** Each steering vector is compared against (i) an
**equal-norm random direction** and (ii) a natural-language **prompt** asking for
the same disposition. Per axis we compute the dose-response of Δm across α and a
per-item **sign test** (exact binomial) of (Δm_real − Δm_random). Crucially,
"significant" on this test only means *differs from random*; **genuine control**
additionally requires |Δm_real| > 1.3·|Δm_random| (the real vector must move the
margin *more*, not merely differently). The target option's letter is balanced
across positions so letter bias cancels.

**Hypotheses.**
- **H1 (dose-response / linear control):** a CAA vector moves the target margin
  monotonically with α, above the random control.
- **H2 (Doya panel):** H1 holds for each of serotonin/patience,
  noradrenaline/exploration, dopamine/reward, not only caution.
- **H3 (fast expertise / "the cook"):** an "expert" vector raises accuracy on a
  task requiring expertise, above random and above a prompt.
- **H5 (capability retention + compositionality):** steering one axis does not
  destroy general capability.

(H4, human-likeness, is left to future work.)

**Models and compute.** Qwen2.5-Instruct at 0.5B, 3B, 7B. The 7B runs used an RTX
5090 (PyTorch cu128, Blackwell sm_120) in short windows; everything is
reproducible from the repo (`experiments/run_*.py`).

## 4. Experiments and Results

### 4.1 H1 — Control of the caution/risk axis, and its scale dependence

On a balanced set of risk decisions, the caution vector drives the safe-vs-risky
logit margin monotonically with α and far beyond a random direction. On
Qwen2.5-7B (n = 162, baseline margin ≈ 0), the vector shifts the margin by
**+3.86** at α = −1 versus **+0.70** for the random control; the per-item sign
test is **141/162, p ≈ 2.3 × 10⁻¹²**. A later run at the sweep-selected layer 22
reproduces this at **156/160, p ≈ 1.6 × 10⁻¹²**. The effect **flips a decision**
in up to 100% of items at modest α. The caution *prompt* also works, but the
vector's control is cleaner and graded.

The effect is **scale-dependent**. At 0.5B the signal is weak and non-monotone
(+5.6 pp at best); at 3B it is absent — the model is not cleanly steerable at the
tested layer, with real and random directions collapsing the margin by nearly
equal amounts (81/162, p = 1.0). So **H1 holds, but as an emergent property of the
larger, more steerable model**, not universally.

### 4.2 A readout correction (methodological result)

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
the constant position offset. Every H1–H3 result in this paper uses the margin;
the saturated probability would have reported H1 as a null.

### 4.3 H2 — The panel does not generalize (and how two false signals were removed)

We tested serotonin/patience, noradrenaline/exploration, dopamine/reward against
caution as a positive control, through three stages that progressively removed
confounds:

1. **Flat layer (L≈19), hand-written items.** All three panel axes came back
   null (patience, the well-powered one, 27/59, p = 0.60).
2. **Layer sweep (6 layers, α = ±1).** This appeared to *rescue* the panel:
   dopamine/reward showed "control" at layer 22 (12/12, p = 5 × 10⁻⁴). But the
   reward items had a **saturated** baseline margin (m₀ = +24): a strong vector
   collapsing a pinned margin consistently is indistinguishable from control under
   a differs-from-random test. We also found the sign test alone mislabels
   patience at layer 10 (p ≈ 0) — there the *random* vector moved the margin 14×
   more than the real one (an anti-effect). Both are why the **genuine-control**
   criterion (|Δm_real| > |Δm_random|) is necessary.
3. **Tightened: each axis at its own best layer, parameterized and de-saturated,
   genuine-control criterion.** Exploration is reparameterized as a bandit sweep
   (n = 28) and reward as a reward-vs-cost sweep that **de-saturates** it
   (m₀: 24 → 5.4, n = 24). The result is unambiguous:

   | axis | layer | n | baseline m₀ | sign test | genuine control |
   |---|---|---|---|---|---|
   | caution (control) | 22 | 162 | −0.04 | **156/160, p = 1.6e-12** | **yes** |
   | patience (serotonin) | 10 | 60 | −4.74 | 30/60, p = 1.0 | no |
   | exploration (noradrenaline) | 18 | 28 | 1.71 | 14/28, p = 1.0 | no |
   | reward (dopamine) | 22 | 24 | 5.37 | 12/24, p = 1.0 | no |

The de-saturated reward task **erases** the stage-2 reward signal (12/24 = chance):
it *was* a saturation artifact. Under full controls, **only caution is reliably
controllable**; the neuromodulator panel does not generalize on this model.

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
must be checked per vector.

## 5. Discussion

The sufficiency claim **S** is *partly* vindicated and *mostly* not. One of
Doya's axes — the risk/caution dimension — behaves exactly as the linear-control
literature predicts: a direction estimated from a dozen contrastive pairs
controls the disposition dose-dependently, far beyond a norm-matched random
direction, with large statistical power. That is a real, non-trivial instance of
"a cheap vector moves cognition."

But the same method, applied with equal care to the other three canonical
neuromodulator axes, finds **no reliable control** — and the instructive part is
*how hard that negative was to establish*. Two different confounds (readout
saturation; a differs-vs-beats metric) each produced a *false signal* that pointed
the other way, and only parameterizing the items to remove saturation and adding
the |real|>|random| criterion dissolved them. We take two lessons. (i)
**Steerability is axis-specific and layer-specific**, not a generic property of
"neuromodulator-like" directions; caution may simply be an unusually salient
linear axis in instruction-tuned models (plausibly because RLHF shapes risk and
safety behavior heavily). (ii) **Claims of linear control are easy to fake** on
confident models; graded, unsaturated readouts and a superiority-over-random
criterion are not optional.

The expertise negative is cleaner: on a task with genuine headroom, a disposition
vector did not inject skill. This is consistent with a simple view — steering
changes *stance*, not *knowledge or procedure*; where a task needs the latter, a
prompt that elicits latent deliberation does at least as well.

## 6. Limitations and Threats to Validity

- **One model family.** All results are Qwen2.5. Scale-dependence (0.5B/3B/7B) is
  within-family; cross-architecture replication is needed.
- **Best-of-six layers.** The panel nulls are at each axis's best of a coarse
  six-layer sweep; a finer grid could still find a controllable layer. The
  negatives are "no evidence of control," not "proof of impossibility."
- **Forced-choice proxy.** We measure dispositions via option logits, not
  open-ended behavior; a vector could shift generation in ways the margin misses.
- **Contrast-pair quality and n.** The caution axis has the most and sharpest
  contrast pairs; weaker panel vectors could reflect weaker extraction, though the
  de-saturated, powered re-run makes this less likely for reward/patience.
- **Compositionality (part of H5) and human-likeness (H4)** are untested.

## 7. Conclusion

Testing the neuromodulator-vector hypothesis as a sufficiency claim on frozen
Qwen2.5 models, we find **one** cleanly, dose-dependently, powered-controllable
cognitive axis (risk/caution, at 7B), **not** a controllable neuromodulator
panel, and **no** fast skill-transplant. The most transferable output may be
methodological: on confident LLMs, measure the logit margin rather than the
option probability, demand superiority over a norm-matched random direction rather
than mere difference, and de-saturate your tasks — because each of those, omitted,
produced a false result here before it was corrected.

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
`run_margin.py` (H1 at 7B/3B, margin readout), `run_graded.py` (the saturation
diagnosis), `run_panel.py` (H2, per-axis layers, genuine-control),
`run_layersweep.py` (per-axis layer diagnostic), `run_h3.py` (non-saturated
expertise probe). Raw outputs: `results/*.json`. Full chronological log with
every statistic: `RESULTS.md`.

## Appendix B — The arc, as a cautionary table

| stage | what it said about the panel | the confound it still had |
|---|---|---|
| flat layer 19, hand items | null | wrong layer; saturated reward; metric |
| 6-layer sweep, α=±1 | "reward (dopamine) is controllable!" | saturated reward margin; differs≠beats |
| per-axis layer, de-saturated, powered, \|real\|>\|random\| | only caution | — (the trustworthy stage) |
