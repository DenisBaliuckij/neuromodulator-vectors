# neuromodulator-vectors

Do a handful of low-dimensional **control vectors** turn a language model's
"mainstream" cognition into a specific one — the way neuromodulators and
hormones tune the brain? This repo tests an operational version of that
hypothesis with **contrastive activation-addition (CAA)** steering vectors.

- **Design / article:** [`docs/article-design.md`](docs/article-design.md) — thesis,
  theoretical background (predictive brain; Doya's neuromodulation→RL-meta-parameter
  map; precision/gain), related work (RepE, CAA, persona vectors), five testable
  hypotheses, and the full experiment protocol.
- **Library:** `src/nmvec/` — `Recorder`/`Steerer` hooks on the residual stream,
  CAA `caa_vector` extraction, forced-choice `choice_probs` scoring. Architecture-
  neutral (GPT-2 / Llama / Qwen / NeoX).
- **Minimum experiment:** `experiments/run_min_experiment.py` — extracts a
  "caution / risk-aversion" vector and measures the probability of the *safe*
  choice across forced-choice decisions as the vector is scaled (dose-response),
  vs. a random-direction control and a prompt-only control.

## Run (CPU, containerized)

```bash
docker build -t nmvec .
docker run --rm -v $PWD/results:/app/results -v /path/to/hf-cache:/cache/hf nmvec \
  python -m pytest                       # unit tests on a tiny model
docker run --rm -v $PWD/results:/app/results -v /path/to/hf-cache:/cache/hf nmvec
  # -> runs the minimum experiment on Qwen2.5-0.5B-Instruct, writes results/min_experiment.json
```

Everything is **CPU-only** (torch CPU wheel), so it never contends with a GPU
LLM endpoint. The design doc's full-scale runs (Llama-3.1-8B / Qwen2.5-7B with
the whole neuromodulator panel) need GPU headroom and are the next phase.

## Status
Phase-2 proof-of-mechanism. Phase 1 (design) complete; full panel + larger
models pending GPU availability. This is research on open models; steering is
dual-use (see the design doc's ethics section).
