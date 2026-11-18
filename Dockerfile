FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=8 \
    PYTHONPATH=/app/src

# CPU-only torch — no CUDA, so this never contends with a GPU LLM endpoint.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install "transformers>=4.44" "safetensors>=0.4" "huggingface-hub>=0.24" "numpy>=1.26" pytest

WORKDIR /app
COPY src ./src
COPY experiments ./experiments
COPY tests ./tests
COPY pytest.ini ./

CMD ["python", "experiments/run_min_experiment.py"]
