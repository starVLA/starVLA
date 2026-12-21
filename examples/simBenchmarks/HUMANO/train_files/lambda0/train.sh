#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export STARVLA_DISABLE_DEEPSPEED=1
exec "${LAMBDA0_PYTHON:-python}" -m starVLA.training.train_starvla \
    --config_yaml "$root/examples/simBenchmarks/HUMANO/train_files/lambda0/train.yaml" "$@"
