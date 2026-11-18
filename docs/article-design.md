# Neuromodulator Vectors: do a handful of control directions turn a language model's "mainstream" cognition into a specific one — the way hormones and neuromodulators tune the brain?

**Working title (article):** *Simulated Neuromodulator Vectors: low-dimensional control of a language model as a model of neuromodulatory cognition.*

**Status:** Phase-1 design document — theory, related work, hypotheses, and the full experiment protocol. **No model is built yet.** Phase 2 (build the steered model on corpus-host's GPU and run the comparison) begins only after you approve this design.

**Author:** Denis · Draft 2026-11-18.

---

## 1. The idea in one paragraph

A large language model and the human neocortex are both, to a first approximation, **prediction machines**: they learn a generative model of their input and act by sampling from it. What a base model lacks — and what a human always has — is a **mode**: a small set of slow, global signals that bias the whole system toward one *way* of thinking (cautious vs. impulsive, exploratory vs. exploitative, skeptical vs. credulous, novice vs. expert). In the brain these signals are the **neuromodulators and hormones** (dopamine, serotonin, noradrenaline, acetylcholine, cortisol, oxytocin…): a handful of chemicals, broadcast diffusely, that re-tune an otherwise fixed network. The central claim of this work is that **the LLM analogue of a neuromodulator is a single direction in activation space**, and that adding such a direction at inference time reproduces, in a controllable and measurable way, the cognitive shifts those chemicals produce — *including the fast acquisition of expertise*. Humans need years to become the "trained cook"; we show the corresponding **expertise vector can be extracted in hours** from contrastive examples and injected, giving a plain model expert-like behaviour on analysis tasks without retraining.

This reframes the grand, unfalsifiable slogan ("the brain *is* an LLM") into a **sharp, testable sufficiency claim**: *a small number of low-dimensional, cheaply-computed control vectors is sufficient to move a frozen LLM's behaviour along the same axes that neuromodulators move human cognition, and to transfer a skill without weight updates.*

---

## 2. The hypothesis, stated precisely

Let `M` be a frozen pretrained LLM with residual-stream activations `h_ℓ(x) ∈ ℝ^d` at layer `ℓ`. Define a **neuromodulator vector** `v ∈ ℝ^d` and a steered model `M_{v,α}` that, at inference, adds `α·v` to `h_ℓ` at a chosen set of layers/positions.

- **H1 (Existence / linear control).** For each targeted cognitive axis (risk-tolerance, exploration, skepticism, patience, affect, domain-expertise…) there exists a direction `v` such that increasing `α` moves the model's behaviour monotonically along that axis — a **dose–response** curve — while a random direction `v_rand` of equal norm does not.
- **H2 (Neuromodulator correspondence).** The directions that control these axes behave like their biological namesakes under the **Doya (2002) metalearning map** (dopamine↔reward/temporal-difference optimism; serotonin↔temporal discounting/patience; noradrenaline↔exploration–exploitation / "temperature"; acetylcholine↔learning-rate / weight-on-evidence) and the **predictive-processing precision map** (neuromodulators set the gain on prediction error). Concretely, the "noradrenaline" vector should trade off exploration vs. exploitation; the "acetylcholine" vector should change how strongly new in-context evidence overrides the prior.
- **H3 (Fast expertise, the "cook" claim).** A **domain-expertise vector**, extracted in ≤ a few GPU-hours from contrastive (expert vs. layperson) responses, raises the base model's performance on that domain's *analysis* tasks by a margin comparable to light finetuning, at a tiny fraction of the cost and with **no weight update**.
- **H4 (Human-likeness).** On tasks with known human response distributions (judgment-and-decision-making, cognitive-reflection, framing/risk), the steered model's distribution of answers can be pushed **closer to a chosen human population** than the base model's — i.e. the vectors recover recognizable human "modes," not arbitrary behaviour.
- **H5 (Compositionality & locality).** Vectors for distinct axes are approximately **orthogonal and composable** (combining "high-arousal" + "expert" yields both effects), and steering **preserves general capability** (small drop on held-out benchmarks), as reported for contrastive steering methods.

Falsification is built in: if only `v_rand` is needed, or if dose–response is flat, or if expertise vectors don't transfer skill, or if steering destroys general capability, the sufficiency claim fails.

---

## 3. Theoretical background (the "explanations")

### 3.1 Both systems are predictive/generative models
Predictive-processing and the free-energy framework (Friston) cast the cortex as approximate Bayesian inference: it minimizes a variational bound on surprise by predicting its inputs and correcting on error. An autoregressive LLM is trained on exactly that objective — next-token prediction is next-observation prediction — so the two share a computational skeleton. This is the (defensible, operational) sense in which "the brain is like an LLM"; we do **not** claim architectural identity.

### 3.2 Neuromodulators are the brain's low-dimensional control bus
The network's weights change slowly (a lifetime of learning). On fast timescales, cognition is re-tuned by **diffuse neuromodulation**:
- **Doya (2002), *Metalearning and Neuromodulation*** — neuromodulators set the **meta-parameters of reinforcement learning**: dopamine ≈ the temporal-difference teaching signal; serotonin ≈ the temporal discount factor γ (patience); noradrenaline ≈ the inverse temperature β (exploration/exploitation); acetylcholine ≈ the learning rate / uncertainty-driven plasticity.
- **Predictive-processing precision** — neuromodulators (notably acetylcholine) encode the **precision (gain) on prediction errors**: how much weight new evidence gets against the prior. Abnormal precision-weighting is a leading computational account of psychosis.
- **Modern AI echoes** — *Lifelong RL via Neuromodulation* (2024) builds a "Doya-DaYu" agent that sets learning-rate/exploration from uncertainty; *Mood Swings* adds three neuromodulatory scalars to a deep actor-critic. So the "neuromodulator = scalar/low-dim controller" idea is already productive in RL.

**Key bridge to transformers:** "precision/gain on prediction error" has a natural transformer analogue — the **gain and bias on activations** and the **sharpness of attention**. A globally-added activation vector is a crude but direct way to impose a neuromodulatory gain/bias. "The mainstream way of thinking" is then the model's **default tonic tone** (α = 0); a specific way of thinking is a particular `α·v`.

### 3.3 In LLMs, dispositions are linear directions you can add
A decade of interpretability shows high-level features are often **linear directions** in activation space, and that **adding** such a direction steers behaviour:
- **Representation Engineering (RepE), Zou et al. 2023** — top-down "read" a concept direction, then "control" with it; demonstrated on honesty/truthfulness.
- **Activation Addition (ActAdd)** → **Contrastive Activation Addition (CAA), Rimsky et al. 2024** — build a steering vector as the **mean difference of residual-stream activations** between positive/negative examples of a behaviour; add it at inference with a coefficient. Works **on top of** finetuning/prompting, with **minimal capability loss**.
- **Persona vectors, Anthropic 2025** — personality **traits are linear directions**; extract from contrastive responses; **monitor** and **steer** (evil, sycophancy, hallucination, humour, optimism…).
- **Task/function vectors** (task vectors from in-context learning; function vectors) — even *tasks* compress to a single transportable vector.

The **mechanism we need already exists and is cheap**: a contrastive dataset → a mean-difference vector → an inference-time add. That is the "compute the disposition in hours, not a lifetime" result the hypothesis asks for.

### 3.4 Why this is the right operationalization of the user's intuition
"Neuromediators/hormones are the vectors that give the mainstream way of thinking" becomes: *tonic neuromodulatory tone = the default activation offset; a shift in tone = a steering vector.* "A trained cook handles a cooking task far better than an ordinary person, and it takes time to learn" becomes: *the expertise disposition is normally distilled into weights over long training, but it can be captured as a direction from a few contrastive expert/non-expert traces and transplanted instantly.*

---

## 4. Related work (the "similar articles")

| Theme | Work | Relevance |
|---|---|---|
| Steering by activation vectors | Zou et al., *Representation Engineering* (arXiv 2310.01405, 2023) | read/control concept directions |
| | Turner et al., *Activation Addition / ActAdd* | single-pair steering (precursor) |
| | Rimsky et al., *Steering Llama-2 via Contrastive Activation Addition* (ACL 2024, arXiv 2312.06681) | **mean-difference** steering vectors, our core extraction recipe |
| | Anthropic, *Persona Vectors* (arXiv 2507.21509, 2025) | traits as linear directions; monitor+steer; extraction pipeline + released code |
| Task compression | Hendel et al., *In-Context Learning Creates Task Vectors* (2023); Todd et al., *Function Vectors in LLMs* (2023) | even tasks → one vector |
| Neuromodulation theory | Doya, *Metalearning and Neuromodulation* (Neural Networks, 2002) | neuromodulator ↔ RL meta-parameter map (H2) |
| | Friston et al., predictive coding / precision (e.g. cholinergic precision, 2013) | neuromodulator = gain on prediction error |
| Neuromodulation in AI agents | *Lifelong RL via Neuromodulation* (arXiv 2408.08446, 2024); *Mood Swings* (neuromodulatory scalars in actor-critic) | precedent for low-dim neuromodulatory control in ML |
| LLM "psychology" | emotion-prompting / persona-prompting literature | prompt-level analogue = our control baseline |

**Gap this article fills:** prior steering work targets *safety traits* (honesty, sycophancy) one at a time. No one has (a) organized a **panel of steering vectors explicitly as a neuromodulator model**, tested against the **Doya/precision maps**, (b) tied it to **human-like analysis** with human response distributions, or (c) framed **fast expertise transfer** as the computational analogue of skilled-human learning. That triangulation — neuroscience map × steering mechanism × human-likeness — is the contribution.

---

## 5. The construct we will build (Phase 2 preview)

A **neuromodulator panel**: a small set of named, norm-matched, (ideally) mutually-orthogonalized control vectors, each extracted by CAA-style mean-difference from a dedicated contrastive dataset.

| Vector (working name) | Biological anchor | Behavioural axis we expect to move | Contrastive data (pos vs neg) |
|---|---|---|---|
| **DA** "reward/optimism" | dopamine / TD signal | optimism, reward-seeking, confidence | optimistic vs. pessimistic appraisals |
| **5-HT** "patience" | serotonin / discount γ | temporal patience, risk-aversion, mood | delay-gratification vs. impulsive choices |
| **NA** "arousal" | noradrenaline / inverse-temp β | exploration↔exploitation, focus, decisiveness | explore/novelty vs. exploit/stick |
| **ACh** "evidence-gain" | acetylcholine / precision | weight on new in-context evidence vs. prior | update-on-evidence vs. ignore-evidence |
| **EXPERT⟨domain⟩** | skill learning | domain competence on analysis tasks | expert vs. layperson answers in a domain |
| (optional) **OXT/COR** | oxytocin/cortisol | affiliation/empathy; stress/threat-focus | warm/cooperative vs. detached; threat vs. calm |

These are hypotheses about *what the data will yield*, not assumptions baked into the model: extraction is unsupervised-ish (mean difference), and whether a clean axis emerges is itself a result.

---

## 6. Experiment design

### 6.1 Models & compute
- **Open-weight models** so activations are accessible: **Llama-3.1-8B-Instruct** and **Qwen2.5-7B-Instruct** (the persona-vectors models — lets us reuse their released pipeline/code). A 1–3B model for cheap sweeps.
- **Compute:** corpus-host's GPU (RTX 5090), in a container (per the project's "all work in containers" rule). Inference-time steering only — **no training of base weights**.

### 6.2 Vector extraction (the cheap part — "hours not a lifetime")
For each panel entry: assemble ~100–1000 contrast pairs; run both sides through `M`; take the **mean difference of residual-stream activations** per layer; select the best layer(s) by validation; store `v`. Log wall-clock + GPU-hours + data size (this *is* a headline result for H3).

### 6.3 Conditions (per task)
1. **Base** (α = 0) — the "mainstream" model.
2. **Steered** (`M_{v,α}`), coefficient `α` swept over a grid (dose–response).
3. **Random-direction control** (`v_rand`, matched norm) — isolates "it's this direction, not any perturbation."
4. **Prompt-steering control** — the same disposition requested via a system prompt (e.g. "you are an expert chef / a cautious analyst") — isolates "activation steering beats just asking."
5. **Finetune control** (H3 only, optional) — LoRA on the same contrastive data — the cost/benefit yardstick for the expertise vector.

### 6.4 Tasks ("human-like analysis")
- **Judgment & decision-making:** risk/framing problems, Cognitive-Reflection-Test-style items, intertemporal choice, base-rate/anchoring — where **human** response *distributions* are documented (tests H2, H4).
- **Exploration vs. exploitation:** multi-armed-bandit / 20-questions / hypothesis-search tasks (tests the NA vector).
- **Evidence integration:** in-context belief-updating tasks where a prior must yield (or not) to new evidence (tests the ACh/precision vector directly).
- **Expertise transfer (the cook):** a domain QA/analysis benchmark (e.g. a professional domain — culinary, medical triage reasoning, legal issue-spotting, code review). Measure base vs. EXPERT-vector vs. prompt vs. LoRA (tests H3).
- **Capability retention:** a standard general benchmark (MMLU subset, GSM8K subset) run under every steering condition (tests H5).

### 6.5 Metrics
- **Dose–response:** behavioural axis score vs. α (monotonic for `v`, flat for `v_rand`). 
- **Task performance:** accuracy / expert-rated quality.
- **Human-likeness:** distance (e.g. JS-divergence) between model and human answer distributions.
- **Directional specificity:** does DA move optimism but not patience, etc. (confusion matrix of vector × axis).
- **Orthogonality & composition:** cosine between vectors; do combined injections give additive effects (H5).
- **Cost:** GPU-hours & data to reach a given effect size, vector vs. LoRA (H3).
- **Capability delta:** general-benchmark drop under steering (H5).

### 6.6 Ablations
Layer choice; coefficient grid; number of contrast pairs (data-efficiency curve — core to "hours"); all-positions vs. post-prompt injection; cross-model transfer of a vector (does an expertise vector trained on Llama partially transfer to Qwen after alignment).

### 6.7 What confirms vs. falsifies
- **Confirms:** monotone dose–response for `v` but not `v_rand` (H1); the panel reproduces the Doya/precision axes (H2); the expertise vector approaches LoRA quality at a fraction of cost (H3); steered distributions move toward human ones (H4); vectors compose with small capability loss (H5).
- **Falsifies / limits:** flat or non-specific responses; expertise vectors that don't transfer skill; unavoidable capability collapse; axes that don't line up with the neuromodulator map (which would still be an interesting negative result about the analogy).

---

## 7. Risks, limitations, ethics
- **Analogy ≠ identity.** We test a *sufficiency/behavioural* claim, not that the brain is literally a transformer. The paper will state this plainly.
- **Anthropomorphism.** "Dopamine vector" is a named hypothesis about an axis, not a claim the model has dopamine. Naming is justified only if H2 holds.
- **Steering is dual-use.** The same method that adds expertise can add sycophancy or deception (persona-vectors' own warning). Scope: research on open models; we measure, and report, the capability/safety trade-offs rather than shipping a persuasion tool.
- **Confounds.** Prompt-steering and random-direction controls are mandatory so effects aren't "any nudge works."

## 8. Deliverables & plan
- **Phase 1 (this document):** theory, related work, hypotheses, protocol. ← *awaiting your approval.*
- **Phase 2 (on approval):** containerized prototype on corpus-host — extraction pipeline + the steered-vs-base evaluation on 1–2 axes and one expertise domain as a **minimum publishable experiment**, then expand to the full panel.
- **Phase 3:** write-up as an article (with the figures the experiments produce) + a reproducible repo.

## 9. References (to be finalized with exact bibliographic data)
1. Zou et al. (2023) *Representation Engineering: A Top-Down Approach to AI Transparency.* arXiv:2310.01405. code: github.com/andyzoujm/representation-engineering
2. Rimsky et al. (2024) *Steering Llama-2 via Contrastive Activation Addition.* ACL 2024; arXiv:2312.06681.
3. Turner et al. (2023) *Activation Addition: Steering Language Models Without Optimization* (ActAdd).
4. Anthropic / Chen et al. (2025) *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* arXiv:2507.21509. code: github.com/safety-research/persona_vectors
5. Hendel et al. (2023) *In-Context Learning Creates Task Vectors*; Todd et al. (2023) *Function Vectors in Large Language Models.*
6. Doya, K. (2002) *Metalearning and Neuromodulation.* Neural Networks 15, 495–506.
7. Friston, K. et al. — predictive coding & precision / cholinergic neuromodulation (e.g. 2013).
8. *Lifelong Reinforcement Learning via Neuromodulation* (2024), arXiv:2408.08446; *Mood Swings: neuromodulatory scalars in deep actor-critic.*
