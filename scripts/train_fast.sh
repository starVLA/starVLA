#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# StarVLA One-Click Accelerated Training Launcher
#
# Loads an opt-in speed preset (default: presets/fast.env) without
# modifying any upstream YAML configuration or default launch scripts.
#
# Examples:
#   # Stage-2 final preset (4.61x QwenPI_v3 / 3.15x QwenGR00T / 2.31x QwenOFT)
#   bash scripts/train_fast.sh --config_yaml <path/to/config.yaml>
#
#   # Stage-1 strictly lossless N1 preset (Action DiT stays full FP32)
#   STARVLA_PRESET=presets/fast_lossless_n1.env \
#     bash scripts/train_fast.sh --config_yaml <path/to/config.yaml>
#
#   # Disable preset (unmodified upstream baseline)
#   STARVLA_PRESET=null bash scripts/train_fast.sh --config_yaml <path/to/config.yaml>
#
#   # Multi-GPU via accelerate (set NPROC_PER_NODE>1 or USE_ACCELERATE=1)
#   NPROC_PER_NODE=4 bash scripts/train_fast.sh --config_yaml <path/to/config.yaml>
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

export STARVLA_PRESET="${STARVLA_PRESET:-presets/fast.env}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
USE_ACCELERATE="${USE_ACCELERATE:-0}"

if [[ "${NPROC_PER_NODE}" -le 1 && "${USE_ACCELERATE}" != "1" ]]; then
    export STARVLA_DISABLE_DEEPSPEED="${STARVLA_DISABLE_DEEPSPEED:-1}"
    exec python3 starVLA/training/train_starvla.py "$@"
else
    exec accelerate launch \
        --num_processes "${NPROC_PER_NODE}" \
        starVLA/training/train_starvla.py "$@"
fi
