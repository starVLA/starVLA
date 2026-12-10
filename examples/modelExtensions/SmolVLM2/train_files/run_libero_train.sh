#!/bin/bash
# LIBERO training for SmolVLM2 + PI (layer-wise flow-matching) head.
# Mirrors examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh with
# environment overrides so it also runs on a single GPU.
#
# Usage:
#   bash examples/modelExtensions/SmolVLM2/train_files/run_libero_train.sh
#   MAX_STEPS=3000 PER_DEVICE_BS=16 bash examples/modelExtensions/SmolVLM2/train_files/run_libero_train.sh
#
# Environment overrides:
#   BASE_VLM       - HF id or local path (default HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
#   DATA_MIX       - libero_all / libero_spatial / ...
#   MAX_STEPS      - default 80000 (upstream guideline)
#   PER_DEVICE_BS  - default 16 (matches upstream run_libero_train.sh)
#   ATTN_IMPL      - default sdpa
#   FREEZE_MODULES - default 'qwen_vl_interface' (single-GPU-friendly);
#                    pass '' for full fine-tuning like upstream
#   NUM_PROCESSES  - default: number of visible GPUs

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/../../../.." && pwd)}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

BASE_VLM="${BASE_VLM:-HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
DATA_MIX="${DATA_MIX:-libero_all}"
MAX_STEPS="${MAX_STEPS:-80000}"
PER_DEVICE_BS="${PER_DEVICE_BS:-16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
ENABLE_GRAD_CKPT="${ENABLE_GRAD_CKPT:-true}"
FREEZE_MODULES="${FREEZE_MODULES-qwen_vl_interface}"
RUN_ID="${RUN_ID:-smolvlm2_pi_${DATA_MIX}}"
WARMUP_STEPS="${WARMUP_STEPS:-5000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10000}"

LIBERO_DATA_ROOT="${LIBERO_DATA_ROOT:-playground/Datasets/LEROBOT_LIBERO_DATA}"
CONFIG_YAML="examples/modelExtensions/SmolVLM2/train_files/smolvlm2_libero.yaml"
ACCEL_CONFIG="starVLA/config/deepseeds/deepspeed_zero2.yaml"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"

mkdir -p "${RUN_ROOT_DIR}/${RUN_ID}"
cp "$0" "${RUN_ROOT_DIR}/${RUN_ID}/" || true

export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=10000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

num_processes="${NUM_PROCESSES:-$(nvidia-smi -L | wc -l)}"

echo "[smolvlm2-vla] BASE_VLM=${BASE_VLM}  DATA_MIX=${DATA_MIX}  STEPS=${MAX_STEPS}"
echo "[smolvlm2-vla] PER_DEVICE_BS=${PER_DEVICE_BS}  GPUs=${num_processes}  FREEZE_MODULES='${FREEZE_MODULES}'"

accelerate launch \
  --config_file "${ACCEL_CONFIG}" \
  --num_processes "${num_processes}" \
  --num_machines 1 \
  starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG_YAML}" \
  --framework.name SmolVLM2PI \
  --framework.qwenvl.base_vlm "${BASE_VLM}" \
  --framework.qwenvl.attn_implementation "${ATTN_IMPL}" \
  --framework.qwenvl.enable_gradient_checkpointing "${ENABLE_GRAD_CKPT}" \
  --datasets.vla_data.data_root_dir "${LIBERO_DATA_ROOT}" \
  --datasets.vla_data.data_mix "${DATA_MIX}" \
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BS}" \
  --trainer.max_train_steps "${MAX_STEPS}" \
  --trainer.num_warmup_steps "${WARMUP_STEPS}" \
  --trainer.freeze_modules "${FREEZE_MODULES}" \
  --trainer.save_interval "${SAVE_INTERVAL}" \
  --trainer.logging_frequency 100 \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --run_id "${RUN_ID}"