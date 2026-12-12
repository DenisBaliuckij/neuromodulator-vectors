#!/usr/bin/env bash
# GPU window on corpus-host for protocol v2: step 5 (exploratory exploration
# re-run with the A/B fix) + validation for all three targets. NEVER the test.
#
# Frees VRAM by stopping the production LLM container (llama-inkling) and ALWAYS
# restarts it on exit (trap), even if a step fails or the SSH session drops.
# Run detached:  nohup bash gpu_window.sh > window.log 2>&1 &
set -u
REPO=${REPO:-$HOME/nmvec-v2}
OUT=${OUT:-$REPO/results/v2}
HF=/mnt/text-corpus/hf-cache
GIT_COMMIT=${NMVEC_GIT_COMMIT:?set NMVEC_GIT_COMMIT to the commit being run}
PROD=llama-inkling
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

restore() {
  log "restoring $PROD"
  docker start "$PROD" >/dev/null 2>&1 || log "WARN: docker start $PROD failed"
  for i in $(seq 1 60); do
    if curl -sf -m 5 http://127.0.0.1:8081/health >/dev/null 2>&1; then log "$PROD healthy"; break; fi
    sleep 5
  done
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  log "WINDOW CLOSED"
}
trap restore EXIT

C="--rm --gpus all --user $(id -u):$(id -g) -v $REPO:/app -v $HF:/cache/hf -e HF_HOME=/cache/hf -e HOME=/tmp -e USER=nmvec -e LOGNAME=nmvec -e HF_HUB_OFFLINE=1 \
   -e HF_HUB_DISABLE_TELEMETRY=1 -e PYTHONPATH=/app/src -e NMVEC_DEVICE=cuda -e NMVEC_HASH_WEIGHTS=0 \
   -e NMVEC_GIT_COMMIT=$GIT_COMMIT -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -w /app"

log "WINDOW OPEN: stopping $PROD"
docker stop "$PROD" >/dev/null
for i in $(seq 1 30); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$free" -ge 20000 ] && break; sleep 2
done
log "free VRAM ${free} MiB"
if [ "$free" -lt 20000 ]; then log "ABORT: not enough VRAM"; exit 1; fi

step() { # name timeout cmd...
  local name=$1 to=$2; shift 2
  log "START $name"
  timeout "$to" docker run $C "$@" > "$OUT/$name.log" 2>&1
  log "DONE $name rc=$?"; grep -E "SELECTED|Traceback|Error|saved" "$OUT/$name.log" | tail -5
}

# Step 5 (exploratory): exploration axis, A/B-fixed items, the layers claimed before (2, 4) and audited (18)
[ "${SKIP_EXPLORE:-0}" = 1 ] || step explore_fix_qwen 15m -e NMVEC_MODEL=Qwen/Qwen2.5-7B-Instruct -e NMVEC_AXIS=exploration \
  -e NMVEC_LAYERS=2,4,18 -e NMVEC_OUT_DIR=/app/results/v2/explore_fix_qwen \
  nmvec-cuda python experiments/run_confirm_sweep.py

# Step 6: validation (selection of layer / alpha / pole); the test split is not read
step "validate${TAG:+_$TAG}" 75m -e NMVEC_OUT_DIR=/app/results/v2/confirm_v2 -e NMVEC_MAX_MINUTES=${MAX_MINUTES:-60} \
  -e NMVEC_TARGETS=${TARGETS:-qwen:caution,qwen:exploration,mistral:caution} \
  nmvec-cuda python experiments/confirm_v2.py validate

log "ALL STEPS DONE"
