#!/usr/bin/env bash
set -euo pipefail
suite=${1:?Usage: evaluate_lambda0_suite.sh SUITE [id|ood/DIMENSION]}
condition=${2:-id}
case "$suite" in basic|advanced|condition|goal|long|movement|object|spatial) ;; *) echo "Unknown suite: $suite" >&2; exit 2;; esac
case "$condition" in id|ood/background|ood/camera|ood/distractor|ood/language|ood/lighting|ood/robot_initial|ood/sensor_noise) ;; *) echo "Unknown condition: $condition" >&2; exit 2;; esac
starvla_root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${HUMANO_ROOT:?Set HUMANO_ROOT}"
: "${LAMBDA0_PYTHON:?Set LAMBDA0_PYTHON to the model environment Python}"
: "${LAMBDA0_CHECKPOINT:?Set LAMBDA0_CHECKPOINT to a native model directory or starVLA weight file}"
: "${LAMBDA0_DATASET:?Set LAMBDA0_DATASET to its normalization dataset key}"
: "${EVAL_ROOT:?Set EVAL_ROOT}"
seed=${SEED:-42}
output="$EVAL_ROOT/$condition/$suite/seed$seed"
test ! -e "$output" || { echo "Output already exists: $output" >&2; exit 1; }
export LAMBDA0_DATASET
export LAMBDA0_SUITE="$suite"
export PYTHONPATH="$starvla_root:$HUMANO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data MUJOCO_GL=egl
exec "${HUMANO_PYTHON:-$HUMANO_ROOT/.venv/bin/python}" "$HUMANO_ROOT/scripts/run/launch_evaluation.py" \
    --policy remote --server-module examples.simBenchmarks.HUMANO.eval_files.serve_lambda0 \
    --server-python "$LAMBDA0_PYTHON" --server-host 127.0.0.1 \
    --run-dir "$LAMBDA0_CHECKPOINT" --suite-config "$HUMANO_ROOT/configs/suites/$suite.json" \
    --data-root "$HUMANO_ROOT/data/eval/$condition" --eval-dir "$output" \
    --data-format lerobot --sim-mode mujoco_isaac --episode-start 0 \
    --num-episodes "${NUM_EPISODES:-25}" --gpu-ids "${GPU_IDS:-0}" \
    --seed "$seed" --fast --headless --no-save-video
