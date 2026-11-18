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
