#!/usr/bin/env bash
# Fine-tune converted starVLA weights using their saved run configuration.
# Suite names: basic, advanced, condition, goal, long, movement, object, spatial.
# Change BOTH the checkpoint directory and data_mix when switching suites:
#   SUITE=advanced
#   bash train_starvla.sh "$CHECKPOINT_ROOT/$SUITE/gr00t-starvla" "$HUMANO_DATA" 20000 \
#       --datasets.vla_data.data_mix "humano_${SUITE}" \
#       --framework.qwenvl.base_vlm "$GR00T_BACKBONE_PATH" \
#       --run_id "cosmos_gr00t_${SUITE}_finetune"
# HUMANO_DATA contains train/<suite>/<task>/{data,meta,videos}.
# Joint training: use humano_all and explicitly choose initialization weights.
# Single-task smoke/debug only: use humano_box_lifting.
# The HUMANO per-suite training budget is 20000 optimizer steps; evaluation uses task budgets.
# TRAIN_STEPS, --datasets.vla_data.per_device_batch_size and
# --trainer.learning_rate.base control training duration, batch size and learning rate.
set -euo pipefail
if [[ ${1:-} == --help || $# -lt 3 ]]; then
    echo "Usage: $0 CHECKPOINT DATA_ROOT TRAIN_STEPS [starVLA dotlist overrides...]"
    echo "Suite override: --datasets.vla_data.data_mix humano_<suite> (default: basic)"
    echo "Suites: basic advanced condition goal long movement object spatial; all for joint training"
    echo "Select matching CHECKPOINT_ROOT/<suite>/gr00t-starvla; DATA_ROOT contains train/<suite>/<task>."
    echo "Optional override: --framework.qwenvl.base_vlm /path/to/Cosmos-Reason2-2B"
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
checkpoint=$(realpath "$1")
data_root=$(realpath "$2")
max_steps=$3
shift 3
if [[ ! $max_steps =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAIN_STEPS must be a positive integer" >&2
    exit 2
fi
cd "$(dirname "$0")/../../../../.."
if [[ -f "$checkpoint/final_model/pytorch_model.pt" ]]; then
    checkpoint="$checkpoint/final_model/pytorch_model.pt"
elif [[ -f "$checkpoint/final_model/model.safetensors" ]]; then
    checkpoint="$checkpoint/final_model/model.safetensors"
fi
if [[ ! -f "$checkpoint" ]]; then
    echo "Expected converted starVLA weights; run convert_checkpoint.py on native directories first." >&2
    exit 2
fi
run_dir="$(dirname "$(dirname "$checkpoint")")"
config_yaml="$run_dir/config.yaml"
[[ ! -f "$run_dir/config.full.yaml" ]] || config_yaml="$run_dir/config.full.yaml"
export STARVLA_DISABLE_DEEPSPEED=1
export WANDB_MODE=${WANDB_MODE:-disabled}
exec python -m starVLA.training.train_starvla \
    --config_yaml "$config_yaml" \
    --trainer.pretrained_checkpoint "$checkpoint" \
    --datasets.vla_data.data_root_dir "$data_root" \
    --trainer.max_train_steps "$max_steps" "$@" \
    --trainer.save_format pt
