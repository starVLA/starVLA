#!/usr/bin/env bash
# The three LIBERO families use StarVLA by default. PEAR recipes use a prepared Ray cluster.
set -euo pipefail

usage() {
    echo "Usage: eval_robot_tasks.sh {libero|libero_plus|libero_pro} [--backend starvla|pear] [arguments...]"
    echo "       eval_robot_tasks.sh {robodojo|robolab} [Hydra overrides...]"
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    libero|libero_plus|libero_pro|robodojo|robolab) benchmark=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
backend=pear
case "$benchmark" in libero|libero_plus|libero_pro) backend=starvla ;; esac
if [[ ${1:-} == --backend ]]; then
    backend=${2:?Set --backend to starvla or pear}
    shift 2
fi
case "$backend" in
    starvla)
        case "$benchmark" in robodojo|robolab) echo "Select the PEAR backend for $benchmark." >&2; exit 2 ;; esac
        repo=$(cd "$script_dir/../../.." && pwd -P)
        export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
        exec "${LIBERO_PYTHON:-python}" -m starRUA.eval_files.robot_tasks.eval_libero "$@" --benchmark "$benchmark"
        ;;
    pear) ;;
    *) echo "Unknown backend: $backend" >&2; exit 2 ;;
esac
: "${PEAR_ROOT:?Set PEAR_ROOT to the PEAR checkout}"
: "${WORK_DIR:?Set WORK_DIR to the workspace prepared by PEAR}"
: "${MODEL:?Set MODEL to the exported Hugging Face checkpoint}"
: "${RUN:?Set RUN to the evaluation output directory}"

# PEAR changes to its own checkout. Resolve caller-supplied paths before handing off.
PEAR_ROOT="$(realpath -e -- "$PEAR_ROOT")"
WORK_DIR="$(realpath -e -- "$WORK_DIR")"
MODEL="$(realpath -e -- "$MODEL")"
RUN="$(realpath -m -- "$RUN")"
MODEL_FILE="$(realpath -e -- "${MODEL_FILE:-$script_dir/qwen35_9b.sh}")"
export PEAR_ROOT WORK_DIR MODEL RUN MODEL_FILE
if [[ -n "${VERL_ENV:-}" ]]; then
    VERL_ENV=$(realpath -e -- "$VERL_ENV")
fi
if [[ -n "${LOCAL_DIR:-}" ]]; then
    LOCAL_DIR=$(realpath -m -- "$LOCAL_DIR")
fi
# A bare org/model value can identify a Hugging Face model.
case "${DRAFT_MODEL:-}" in
    .|..|./*|../*) DRAFT_MODEL=$(realpath -m -- "$DRAFT_MODEL") ;;
esac
if [[ -n "${EPISODES:-}" ]]; then
    IFS=, read -ra files <<< "$EPISODES"
    for i in "${!files[@]}"; do files[i]=$(realpath -e -- "${files[i]}"); done
    EPISODES=$(IFS=,; printf '%s' "${files[*]}")
    export EPISODES
fi
exec bash "$PEAR_ROOT/examples/eval/eval_$benchmark.sh" "$@"
