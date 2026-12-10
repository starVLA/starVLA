#!/bin/bash
# Local smoke test: SmolVLM2 VLM forward + SmolVLM2PI fake-batch checks.
# Usage: bash examples/modelExtensions/SmolVLM2/run_libero_local_smoke.sh

set -euo pipefail

cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD"

GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-sdpa}"
MODEL_ID="${MODEL_ID:-HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"

LOG_DIR="results/smoke"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)

echo "[smoke] GPU=$GPU_ID  ATTN=$ATTN  MODEL=$MODEL_ID"

CUDA_VISIBLE_DEVICES="$GPU_ID" python starVLA/model/modules/vlm/SmolVLM2.py \
  --model_id "$MODEL_ID" \
  --attn "$ATTN" \
  2>&1 | tee "$LOG_DIR/${TS}_smolvlm2_vlm.log"

CUDA_VISIBLE_DEVICES="$GPU_ID" python starVLA/model/framework/VLM4A/SmolVLM2PI.py \
  --model_id "$MODEL_ID" \
  --attn "$ATTN" \
  2>&1 | tee "$LOG_DIR/${TS}_smolvlm2pi.log"

echo "[smoke] Done. Logs in $LOG_DIR/${TS}_*.log"