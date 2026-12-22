#!/usr/bin/env bash
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$recipe_dir/../../../.."

export WANDB_MODE="${WANDB_MODE:-disabled}"

exec accelerate launch \
    --config_file starVLA/config/deepseeds/deepspeed_zero2_offload_optimizer.yaml \
    --module starVLA.training.train_starvla \
    --config_yaml "$recipe_dir/qwen3_moe_oft_libero.yaml" \
    "$@"
