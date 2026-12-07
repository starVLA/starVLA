#!/usr/bin/env bash
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$recipe_dir/../../../.."

export STARVLA_DISABLE_DEEPSPEED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"

exec accelerate launch \
    --config_file "$recipe_dir/qwen4_oft_fsdp2.yaml" \
    --num_cpu_threads_per_process 12 \
    --module starVLA.training.train_starvla \
    --config_yaml "$recipe_dir/qwen4_oft.yaml" \
    "$@"
