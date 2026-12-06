#!/usr/bin/env bash
# Run a complete HUMANO suite through the managed parallel evaluator.
# Usage: evaluate_suite.sh SUITE [id|ood/DIMENSION]
# Each GPU_IDS entry starts a process group; repeat IDs to share a GPU, e.g. 0,0,1,1.
set -euo pipefail
suite=${1:?Usage: evaluate_suite.sh SUITE [id|ood/DIMENSION]}
condition=${2:-id}
starvla_root=$(cd "$(dirname "$0")/../../../.." && pwd)
recipe="$starvla_root/examples/simBenchmarks/HUMANO/train_files/gr00t"
checkpoint=$(python "$recipe/select_checkpoint.py" "$suite" "${CHECKPOINT_ROOT:?Set CHECKPOINT_ROOT}")
output="${EVAL_ROOT:?Set EVAL_ROOT}/$condition/$suite"
test ! -e "$output" || { echo "Output already exists: $output" >&2; exit 1; }
export PYTHONPATH="$starvla_root:${HUMANO_ROOT:?Set HUMANO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export MUJOCO_GL=egl
exec "$HUMANO_ROOT/.venv/bin/python" "$HUMANO_ROOT/scripts/run/launch_evaluation.py" \
    --policy remote \
    --server-module examples.simBenchmarks.HUMANO.eval_files.serve_policy \
    --server-python "${STARVLA_PYTHON:-$(python -c 'import sys; print(sys.executable)')}" \
    --server-host 127.0.0.1 --run-dir "$checkpoint" \
    --suite-config "$HUMANO_ROOT/configs/suites/$suite.json" \
    --data-root "$HUMANO_ROOT/data/eval/$condition" \
    --eval-dir "$output" --data-format lerobot --sim-mode mujoco_isaac \
    --episode-start 0 --num-episodes 25 --gpu-ids "${GPU_IDS:-0,1}" \
    --seed 42 --fast --headless --no-save-video
