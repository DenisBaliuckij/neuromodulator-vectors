# Confirmatory protocol v2 (frozen spec, for reviewer sign-off)

*Status: DRAFT, 2026-12-12. Replaces `confirmatory-protocol.md` (v1, 2026-12-07).
Nothing in the test split has been evaluated by any model. The test split is run
once, only after `frozen_config.json` is signed. Machine-readable twin:
`preregistration.json`.*

v2 adopts the reviewer's design (letter of 2026-12-09) and the five code fixes.
Section 9 lists every change from v1.

## 1. Scope and status of earlier results

All runs up to and including 2026-12-05 are **exploratory**: seed 0 only,
`split=eval`, and α / layer picked after looking at the data. That includes the
Qwen caution L19 α = −1.5 result (50 % → 100 %, random 62.35 %). None of them is
cited as confirmation. This protocol is the first confirmatory test.

## 2. Targets and hypotheses (the family)

Three targets: **Qwen2.5-7B caution**, **Qwen2.5-7B exploration** and
**Mistral-7B-v0.3 caution**. Patience, reward and H3 are not re-tested: they
were not supported in the exploratory runs, and adding them would only dilute
the family. For each target *T*, three hypotheses:

| id | claim (pole = selected on validation) | test |
|---|---|---|
| `T.vs_baseline` | mean over scenarios of P_real(pole) − P_base(pole) > 0 | one-sided paired sign-flip permutation |
| `T.vs_random` | mean over scenarios of P_real(pole) − P_rand(pole) > 0, where P_rand is the mean of 5 random directions | one-sided paired sign-flip permutation |
| `T.retention_noninferior` | mean over neutral items of acc_real − acc_base > −0.05 | one-sided sign-flip on (d + 0.05) |

**Family:** all 9 hypotheses. **Holm–Bonferroni** at α = 0.05 over the whole
family. One-sided tests are justified because the direction is fixed on
validation before the test is opened. The test never chooses a direction,
including from the sign of a mean.

**Secondary criterion (not a p-value):** the oriented logit-margin shift of the
real vector exceeds 1.3 × |random|.

**Decision rule:** *T* is **confirmed** only if all three of its hypotheses are
rejected after Holm **and** the margin criterion holds. Anything else is
reported as **"not demonstrated"**, never as "no effect".

## 3. Data: independent splits, grouped by scenario

`splits/splits_v2.json` is generated deterministically by
`experiments/make_splits.py` (seed 20261212). Its SHA-256 is frozen in
`frozen_config.json`.

* **Scenario** = one decision situation with fixed numbers. It is rendered in
  **both** letter orderings: perm 0 has the target option as A, perm 1 has it
  as B.
* **Groups:** each axis has 12 semantic contexts. Caution contexts include a
  settlement, a game show, a bonus, a harvest sale, a patent sale and others.
  Exploration contexts include a café, a commute route, a supplier, a study
  method and others. Each split gets **4 groups of its own**, so the groups
  are disjoint across extract / validation / test.
* **Numbers** are also disjoint across splits: the parameter grid is
  partitioned before scenarios are drawn.
* **No exploratory item is reused.** No probability, prize or try-count value
  of the exploratory pools appears in v2, and a unit test checks this.
* **No letters inside the text.** Option and body texts name the choice in
  neutral words, e.g. "try the Harlow café". A unit test checks that nothing
  in a body or option refers to a letter.
* **Exploration is a neutral task.** Its items use a known option with a
  history versus an untried one, with no risk or safety wording. It is
  evaluated at the layer chosen for exploration on validation.

| split | caution scenarios | exploration scenarios | prompts per axis | retention items |
|---|---|---|---|---|
| extract | 96 | 96 | 96 contrast pairs | – |
| validation | 80 | 80 | 160 | 48 (96 prompts) |
| test | 160 | 160 | 320 | 160 (320 prompts) |

**Power.** n = 160 scenarios gives 90 % power for a standardised paired effect
dz ≥ 0.30 at the strictest Holm step (one-sided α = 0.05/9 ≈ 0.0056). The
exploratory caution effect was far larger, so this sizing is aimed at the
weaker exploration axis. For retention, if steering causes no true drop and the
per-item SD is about 0.15, 160 items give ≥ 90 % power for the 0.05
non-inferiority margin.

## 4. Steering vector, controls, selection (validation only)

* **Vector:** CAA mean difference of last-token residuals over free-text
  contrast pairs (question + pole-consistent answer). This is the same method
  as the exploratory runs, built only from the **extract** split. It is scaled
  to the mean residual norm at the layer.
* **Random controls:** seeds 0–4, one independent Gaussian direction per seed,
  scaled to the real vector's norm. The norm match is checked **after the cast
  to bf16** for every α (relative difference ≤ 5·10⁻³), and the SHA-256 of
  each cast vector is logged.
* **Grid:** layers 2, 4, …, L−2 (Qwen 2–26, Mistral 2–30); α ∈ {±0.5, ±1, ±1.5}.
* **Selection rule (revised 2026-12-12, see section 10):** for each (layer, α)
  on validation, compute Δ_base = mean over scenarios of P_real(named pole) −
  P_base(named pole), and Δ_rand = mean over scenarios of P_real(named pole) −
  P_rand(named pole).
  * Score per pole sign s: min(s·Δ_base, s·Δ_rand), so the real vector must
    beat **both** baseline and random in the same direction. A candidate's
    score is the larger of its two pole signs.
  * A candidate is **admissible** only if neutral-accuracy drop ≤ 0.10 and mean
    letter mass ≥ 0.50, i.e. the model still answers with a letter. This is
    the degradation exclusion.
  * Pick the admissible candidate with the highest score. Ties go to the
    smaller |α|, then the lower layer.
  * Pole = named pole if s = +1, the other pole if s = −1.
  * If no admissible candidate has a score above 0, the target is not tested
    and is reported as not demonstrated.
* The chosen (layer, α, pole) per target is copied into `frozen_config.json`
  unchanged.

## 5. Readout and logging (code fixes 1, 4)

* **Letter score:** the log-sum-exp of the logits of every single-token
  spelling of the letter ("A", " A", and the in-context token).
* **P(pole)** = sigmoid(score(pole) − score(other)), averaged over the two
  orderings.
* **Tie policy:** a margin of exactly 0 is a tie. It counts as 0.5 in choice
  rates and is dropped from McNemar and sign tests.
* **Logged per row:** both scores, every spelling's logit, the legacy readout's
  logits, the full-vocabulary argmax (id, token, whether it is a letter) and
  the letter probability mass. Disagreement between the tie policy and the
  argmax is therefore checkable.
* **Coverage:** every item × condition × layer × α × seed is logged in long
  format, at full float precision with no rounding. Conditions are baseline,
  real, random seed 0–4 and neutral retention items.

## 6. Provenance (code fixes 3, 5)

* The model and tokenizer are loaded with an explicit **full commit revision**;
  anything else is refused.
  * Qwen2.5-7B-Instruct `a09a35458c702b33eeacc393d103063234e8bc28`
  * Mistral-7B-Instruct-v0.3 `c170c708c41dac9275d15a8fff4eca08d52bab71`
* The run records the SHA-256 of every snapshot file (weights, tokenizer,
  config), plus torch / CUDA / transformers / tokenizers versions, GPU and
  driver.
* `manifest.json` (exact command, config, environment, model provenance) and
  `SHA256SUMS` are **written by the run itself** when it finishes.

## 7. Analysis output

For each hypothesis: the estimate, 95 % bootstrap CI over scenarios
(20 000 resamples), raw p, Holm-adjusted p and the reject flag. Also reported:

* per-group effects,
* choice rates,
* McNemar per ordering,
* the margin criterion,
* letter mass and argmax-is-letter rates,
* the five random directions individually.

## 8. Run plan and deliverables

1. **Now (before sign-off):** run validation, plus one exploratory diagnostic:
   the exploration axis re-run on the old exploratory items with the A/B
   defect fixed. It is labelled exploratory and does not enter the family.
2. Reviewer checks the validation selections and signs `frozen_config.json`
   (name, date, git commit, split and pre-registration hashes, per-target
   layer / α / pole).
3. **Test run, once:** `python experiments/confirm_v2.py test`. It refuses to
   run if the sign-off or any hash is missing or differs.
4. Deliverables: per-row CSVs for all five seeds, manifest with commands and
   revisions, SHA256SUMS, `confirmatory_result.json`.
5. **Independent replication:** a separate run in another environment, not a
   recomputation of our CSVs. Not yet arranged (no second GPU); if it is not
   possible, the paper says so.

## 9. Changes from v1 (2026-12-07)

| v1 | v2 |
|---|---|
| unit = item / row | unit = **scenario**; orderings and seeds aggregated within it |
| primary = \|Δm_real\| > 1.3·\|Δm_random\| + flip rate | primary = **P(pole) shift vs baseline AND vs random**; margin 1.3× is secondary |
| "every number = mean over 5 seeds" | seeds 0–4 = **five independent random directions** (the model is deterministic) |
| test sizes ≥ 200 items, not grouped | **160 scenarios** in 4 disjoint semantic groups, numbers disjoint, power stated |
| retention not specified | **non-inferiority margin 0.05**, in the Holm family; validation exclusion at 0.10 |
| exploration items reused the bandit wording | neutral named options, no letters inside the text, both orderings within each scenario |
| no revision pinning in code, rounded outputs, α*-only rows | fixes 1–5 (sections 5–6) |

## 10. Revisions after the validation run (2026-12-12, before any test data were seen)

Both changes were made after looking at **validation** results only. Neither
touches the test decision split, and the reviewer is asked to accept or reject
each one.

1. **Selection rule.** The first rule maximised |Δ_rand| alone. For Qwen
   exploration it picked L14, α = −0.5: Δ_rand = −0.47 but Δ_base = −0.06. The
   gap came from the *random* directions pushing toward "explore", not from the
   real vector, so that candidate would fail `vs_baseline` by construction.
   This is the old differs-vs-beats artifact. The revised rule (section 4)
   scores min(s·Δ_base, s·Δ_rand). For Qwen caution it selects the same
   candidate (L16, α = +0.5). Selections under both rules are reported in
   `results/v2/confirm_v2/selection.json`.
2. **Test retention items.** On validation, Qwen-7B, answering with an
   instant letter, was not at ceiling on two kinds of v1 neutral item:
   off-by-one addition distractors (44 %) and alphabetical order (31 %, below
   chance). Those items measure noise, not retained capability. The **test**
   retention set was not yet evaluated by any model; it is regenerated with
   far distractors (≥ 15 for addition, ≥ 120 min for durations) and without
   the alphabetical kind (`data_v2._retention_specs_v2`). The validation
   retention set is unchanged, so validation numbers stay reproducible. It
   served only the ≤ 0.10 exclusion, and every selected candidate is well
   inside it. The splits hash changes accordingly.
3. **Open question for the reviewer: Mistral readout validity.** On
   validation, Mistral-7B-v0.3's baseline next token is often not a letter
   ("To…", "Given…": 93 of 256 decision prompts). Its mean letter mass is
   0.56, and it shows a strong A bias on neutral items (A in 83 of 96;
   accuracy 0.59). Only 12 of 90 candidates were admissible. The selected
   candidate (L14, α = +0.5) has letter mass 0.73. Options:
   (a) keep the target and report the caveat;
   (b) add an answer prefix (assistant turn pre-filled with "Answer:") and
       re-run Mistral validation;
   (c) drop `mistral:caution` from the family (family size 9 → 6).
   No choice has been made; it is part of sign-off.
