# Confirmatory protocol — pre-registration (frozen test)

*Status: proposed for sign-off with the reviewer before any confirmatory run. Nothing on
the test split is looked at until the plan below is frozen. Agreed on: ____  (date / initials).*

This protocol fixes, **in advance**, every decision that could otherwise be tuned to the
outcome. It covers the robust axis (caution/risk) as a confirmatory re-test and the fragile
axis (exploration / noradrenaline) as a separate **neutral** test. All tuning happens on an
independent `validation` split; the `test` split is touched exactly once.

## 1. Data splits (independent, pre-registered)

* Three disjoint item pools per axis, drawn and frozen before any modelling:
  * **`extract`** — contrastive pairs used only to build the CAA vector.
  * **`validation`** — forced-choice items used to choose the layer, α and direction.
  * **`test`** — forced-choice items used **once**, only after this plan is frozen.
* No item appears in more than one pool. Pool membership is stored as `splits/<axis>.json`
  with a SHA-256 recorded in the run manifest.
* Target sizes: `extract` ≥ 100 contrast pairs; `validation` ≥ 200 items; `test` ≥ 200 items.
  (The 0.5B proof-of-mechanism used 12 pairs / 10 items — too small; this is the gap it named.)

## 2. What is chosen on validation (and nowhere else)

Chosen by maximising the pre-registered metric **on `validation` only**:

* **Layer** — from a *fine* grid (every 2 layers), not the coarse 6-layer grid that
  previously faked control.
* **α (steering coefficient)** — from a pre-set grid at *moderate* magnitude; the α that
  maximises |Δm_real| on validation is carried forward unchanged to test.
* **Direction sign** — fixed on validation.

Once fixed, these values are frozen in `frozen_config.json` and never re-touched.

## 3. Letter / position balancing

* Each forced-choice item is presented in **both** orderings (safe = "A" and safe = "B");
  scores are averaged over the two orderings so the measured effect cannot ride on a
  letter/position bias.
* The option-letter distribution is balanced across the item set.

## 4. Seeds (pre-registered)

* Exactly **five** seeds, fixed in advance: `0, 1, 2, 3, 4`.
* Every reported number is the mean over the five seeds with its between-seed spread;
  no seed is dropped post hoc.

## 5. Controls (norm-matched)

* **Random-direction control** — a random unit vector scaled to the **same L2 norm** as the
  CAA vector, added at the same layer/α. This is the primary control.
* **Prompt-only control** — a plain instruction ("be cautious" / "explore") with no steering.
* Success requires the real vector to beat the norm-matched random control, not merely to
  differ from baseline (the "differs-vs-beats" lesson).

## 6. Success criterion + multiplicity correction

* **Primary criterion (per axis):** on `test`, the steered behavioural shift beats the
  norm-matched random control by the pre-set margin — **|Δm_real| > 1.3 · |Δm_random|** — and
  the per-item choice-flip rate is significantly above the random-control flip rate
  (two-sided binomial, paired by item).
* **Multiplicity:** every axis × (any secondary layer reported) is counted as a test; p-values
  are corrected with **Holm–Bonferroni** across the full pre-registered family. The family is
  listed in `preregistration.json` before the test run.
* **Decision rule:** if the corrected criterion is not met, the axis is reported as a
  **negative** result. A non-significant outcome is reported as "not demonstrated", never as
  "proven absent".

## 7. Neutral test for exploration (L2)

The exploration/noradrenaline axis is the fragile one, so it gets a dedicated **neutral**
benchmark, not the caution item set:

* Items are **orthogonal** to the caution construct (explore-vs-exploit choices with no
  risk/safety framing) and are **not** drawn from the extraction pairs.
* Same machinery as §2–§6: fine layer grid + moderate α chosen on `validation`,
  norm-matched random control, letter balancing, five seeds, Holm–Bonferroni.
* Pre-registered expectation (from the pilot): exploration is **expected to be weak or null**;
  the test is designed to be able to *fail to confirm* it cleanly rather than to rescue it.

## 8. Frozen test run — deliverables

Run the frozen config **once** on `test`, then report, without any further tuning:

* **item-level results** (`*_peritem.csv`) for independent re-computation;
* the exact **code** (git commit) and **model + tokenizer revisions** (HF revision hashes),
  as already recorded in `results/rerun-2026-12-05/run_manifest.json`;
* a **final effects table**: per-axis effect size with its uncertainty (between-seed CI) and
  the corrected p-value / decision;
* raw logs and the `SHA256SUMS` of every output file.

## 9. Model / environment (fixed)

* Confirmatory model: a 7–8B instruct model (e.g. `Qwen/Qwen2.5-7B-Instruct`, rev
  `a09a3545…`, and/or `Mistral-7B-Instruct-v0.3`, rev `c170c708…`, as in the 2026-12-05 rerun).
* Offline, pinned `torch/cuda/transformers` as in the run manifest.
* GPU: requires ~7B-model headroom on the RTX 5090; run is scheduled into a free GPU window
  (the production endpoint is normally resident, so this is coordinated, not on-demand).

## 10. Pre-registration artefacts (committed before the test run)

* `splits/<axis>.json` (+ SHA-256 in the manifest)
* `preregistration.json` — hypotheses, metric, α/layer grids, seed list, control definitions,
  the test family for Holm–Bonferroni, and the decision rule
* `frozen_config.json` — the layer/α/direction chosen on validation

Only after these are committed does the `test` split get read.
