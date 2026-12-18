# v2.1 audit recompute and power (17.12.2026)

No model was run and no test item was read to produce anything in this folder.

| Folder | Script | Content |
|---|---|---|
| `recompute/` | `python experiments/v21_recompute.py` | full v2 validation grid recomputed from `results/v2/confirm_v2/validate_*/validate_*_rows.csv` (split == validation only, checked): conditional and unconditional readouts, family aggregation, per-seed random effects, legacy and strict retention, readout quality for baseline / real / every seed, four 1.3x references, both historical selection rules and a diagnostic run of the v2.1 DRAFT rule |
| `power/` | `python experiments/v21_power.py` | t power (A), exact binomial prevalence power and minimal G (B), exact size of the v2 sign-flip NI test (C), retention NI Monte Carlo for the CP union bound and the stratified score test (D), family-mean test under skew (E), joint power of the 9-hypothesis Holm family (F), sequence budget and the MEASURED 12.12 throughput, labelled as such (G) |

Files in `recompute/`: `grid_all_candidates.csv` (one row per model x axis x layer x alpha x pole), `selections.json`,
`retention_strata.csv` (per task type: strict baseline / real correct, gains, losses, concordant, independent units,
cluster note), `readout_quality.csv`, `seed_quality_*.csv`, `family_effects.csv` (family effects, ICC(1), family dz),
`diagnostics.json`.

Environment of this computation: Python 3.14.4, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1 (see `power/summary.json`).
Monte Carlo parts use fixed seeds.

`questions/` (18.12.2026) — numbers behind `docs/v2.1/open_questions_answers_DRAFT.md`, from
`python experiments/v21_questions.py`: random-direction effects over the v2 validation grid
(`q2_random_direction_effects*.csv`) and the futility-gate stopping probabilities (`q3_futility_gate.csv`).
