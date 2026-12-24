#!/usr/bin/env bash
# Run on an idle training node after freezing the holdout index.
set -euo pipefail
umask 077
: "${MODEL_PATH:?Set MODEL_PATH to the checkpoint to fine-tune}"
: "${RUN_DIR:?Set RUN_DIR to a new output directory}"
: "${DATA_ROOT:?Set DATA_ROOT to the frozen holdout dataset directory}"

export MODEL_PATH RUN_DIR
export GPUS=${GPUS:-8} NNODES=${NNODES:-1} MAX_LENGTH=${MAX_LENGTH:-164096}
epochs=${EPOCHS:-1}
[[ "$epochs" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS must be a positive integer" >&2; exit 2; }
export DATA_FORMAT=cached DATA_INDEX="$DATA_ROOT/train.jsonl"
export PYTHONUNBUFFERED=1
mkdir -p "$RUN_DIR"

plan=$(python -B - "$DATA_ROOT" "$epochs" "$RUN_DIR" "${1:-}" <<'PY'
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

data, epochs, run = Path(sys.argv[1]).resolve(), int(sys.argv[2]), Path(sys.argv[3])
check_only = sys.argv[4] == "--check"
ready = json.loads((data / "READY.json").read_text())
index = data / "train.jsonl"
if ready["held_out_suites"] != ["libero_10", "libero_90"]:
    raise SystemExit("Unexpected holdout suites")
if ready["excluded_benchmarks"] != ["libero_plus", "libero_pro"]:
    raise SystemExit("Unexpected benchmark exclusions")
for name, key in (("train.jsonl", "sha256"), ("selection.json", "selection_sha256")):
    with (data / name).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ready[key]:
            raise SystemExit(f"{name} differs from the frozen receipt")
if {"libero_10", "libero_90"}.intersection(ready["suites"]):
    raise SystemExit("The frozen index includes a held-out suite")
batch, steps = ready["global_batch_size"], ready["steps_per_epoch"]
if not batch > 0 or not steps > 0 or steps * batch != ready["rows"]:
    raise SystemExit("Unexpected training batch plan")
plan = dict(index=str(index), sha256=ready["sha256"], batch=batch, steps=steps,
            epochs=epochs, model=os.environ["MODEL_PATH"], total_steps=steps * epochs,
            nodes=int(os.environ["NNODES"]), gpus_per_node=int(os.environ["GPUS"]))
binding = run / "holdout-launch.json"
with (run / ".binding.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if binding.is_file():
        if json.loads(binding.read_text()) != plan:
            raise SystemExit("Existing run is bound to different training data or a different schedule")
    elif not check_only:
        temp = binding.with_suffix(".tmp")
        temp.write_text(json.dumps(plan, indent=2) + "\n")
        temp.replace(binding)
if check_only:
    print(json.dumps(plan, indent=2))
else:
    print(batch, steps, steps * epochs)
PY
)

if [[ ${1:-} == --check ]]; then
    printf '%s\n' "$plan"
    exit 0
fi
read -r BATCH steps_per_epoch STEPS <<< "$plan"
export BATCH STEPS
# Serialize starts for this node and run and leave existing training alone.
rank=${NODE_RANK:-0}
exec 9>"$RUN_DIR/node-$rank.lock"
flock -n 9
visible=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ $(wc -l <<< "$visible" | tr -d ' ') -ne "$GPUS" ]] || awk '$1 > 1024 {busy=1} END {exit !busy}' <<< "$visible"; then
    echo "Expected $GPUS idle GPUs on this node. Existing GPU work must finish first." >&2
    exit 1
fi
worker_args=()
shm_bytes=$(df -B1 --output=avail /dev/shm | tail -1)
if (( shm_bytes < 128 * 1024 * 1024 * 1024 )); then
    worker_args+=(data.num_workers=0)
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/../train_sequence_parallel.sh" "${worker_args[@]}" \
    "trainer.total_epochs=$epochs" "trainer.save_freq=$steps_per_epoch" "trainer.max_ckpt_to_keep=$epochs"
