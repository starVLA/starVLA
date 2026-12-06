#!/bin/bash
# Local smoke test: InternVL3.5 VLM forward + InternVLPI fake-batch checks.
# Usage: bash examples/modelExtensions/InternVL/run_libero_local_smoke.sh

set -euo pipefail

cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD"

GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-sdpa}"
MODEL_ID="${MODEL_ID:-OpenGVLab/InternVL3_5-1B-HF}"

LOG_DIR="results/smoke"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)

echo "[smoke] GPU=$GPU_ID  ATTN=$ATTN  MODEL=$MODEL_ID"

CUDA_VISIBLE_DEVICES="$GPU_ID" python starVLA/model/modules/vlm/InternVL3_5.py \
  --model_id "$MODEL_ID" \
  --attn "$ATTN" \
  2>&1 | tee "$LOG_DIR/${TS}_internvl_vlm.log"

CUDA_VISIBLE_DEVICES="$GPU_ID" python starVLA/model/framework/VLM4A/InternVLPI.py \
  --model_id "$MODEL_ID" \
  --attn "$ATTN" \
  2>&1 | tee "$LOG_DIR/${TS}_internvlpi.log"

echo "[smoke] Done. Logs in $LOG_DIR/${TS}_*.log"