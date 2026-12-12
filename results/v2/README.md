# Protocol-v2 runs, 2026-12-12 (exploratory step 5 + validation; NO test)

Corpus-host RTX 5090, image `nmvec-cuda` (torch 2.11.0+cu128, transformers 5.23.0),
driver 595.112.07, bf16. Models are pinned:
* Qwen2.5-7B-Instruct `a09a3545…`
* Mistral-7B-Instruct-v0.3 `c170c708…`

Snapshot file hashes are in `weights_sha256.txt`, computed before the window
(`NMVEC_HASH_WEIGHTS=0` inside it; tokenizer and config files are hashed by
each run).

| dir | what | code commit | status |
|---|---|---|---|
| `explore_fix_qwen/` | step 5: exploration axis on the OLD exploratory grid, A/B defect fixed, layers 2/4/18, α ±0.5/1/1.5, random seeds 0–4 | daec069 | exploratory |
| `confirm_v2/validate_qwen/` | validation, Qwen caution + exploration, layers 2–26, α grid, seeds 0–4 | daec069 | validation |
| `confirm_v2/validate_mistral/` | validation, Mistral caution, layers 2–30 | 37dcd96 | validation |
| `confirm_v2/selection.json` | selections under the first rule and the revised rule (protocol §10.1) | 37dcd96 | – |

Each run directory has its own `manifest.json` and `SHA256SUMS`, written by the
run. The row CSVs are stored as `*_rows.csv.gz`; check them with
`gunzip -k *.gz && sha256sum -c SHA256SUMS`.

The two validation runs used different commits. The difference between
daec069 and 37dcd96 does not touch anything validation reads:
* the test retention generator changed,
* the selection rule changed (re-applied offline by `reselect.py`),
* GPU memory is now released between models.

The splits' `axes` and `retention.validation` are byte-identical in both.

`logs/` holds the window logs, including the first window, which failed in
~20 s (`getpwuid`, non-root container) and changed nothing, and the Mistral
OOM in the Qwen window that caused the separate Mistral window.

The **test split has not been evaluated** by any model.
