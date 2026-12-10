#!/usr/bin/env bash
set -euo pipefail

# Optional fast CALVIN evaluation launcher powered by RoboScope Kit (default K1/G1, autotune off).
# Set AUTOTUNE=1 or pass `roboscope eval` flags (e.g. --concurrency K --replicas G --cuda-mps) as arguments.
# The primary WebSocket launchers remain untouched under examples/simBenchmarks/calvin/eval_files/.

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
ROBOSCOPE_BIN="${ROBOSCOPE_BIN:-roboscope}"
STARVLA_PYTHON="${STARVLA_PYTHON:-}"
CKPT="${CKPT:-}"
CALVIN_SUITE="${CALVIN_SUITE:-task_D_D}"
NUM_SEQUENCES="${NUM_SEQUENCES:-}"
RUNTIME="${RUNTIME:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
AUTOTUNE="${AUTOTUNE:-0}"

if [[ -z "${CKPT}" ]]; then
  echo "CKPT is required." >&2
  echo "Usage: CKPT=/path/to/checkpoint.pt [STARVLA_PYTHON=/path/to/starVLA/bin/python] bash $0 [roboscope eval args...]" >&2
  exit 1
fi

policy_args=()
[[ -n "${STARVLA_PYTHON}" ]] && policy_args+=("${STARVLA_PYTHON}")
policy_args+=("${STARVLA_DIR}/examples/modelExtensions/RoboScope-Kit/calvin/roboscope_calvin_policy.py")
[[ "${USE_BF16:-1}" == "0" ]] && policy_args+=(--no-bf16)
[[ -n "${UNNORM_KEY:-}" ]] && policy_args+=(--unnorm-key "${UNNORM_KEY}")
# CONFIG_OVERRIDE: space-separated KEY=VALUE OmegaConf overrides applied to the checkpoint config.
for override in ${CONFIG_OVERRIDE:-}; do policy_args+=(--config-override "${override}"); done
printf -v policy_cmd '%q ' "${policy_args[@]}"

cmd=("${ROBOSCOPE_BIN}" eval calvin "${CALVIN_SUITE}" --checkpoint "${CKPT}" --policy "${policy_cmd% }")

has_sched=false
has_runtime=false
for arg in "$@"; do
  case "${arg}" in
    --quick-test|--concurrency|--concurrency=*|--replicas|--replicas=*|--autotune-strategy|--autotune-strategy=*) has_sched=true ;;
    --runtime|--runtime=*) has_runtime=true ;;
  esac
done

[[ "${AUTOTUNE}" != "1" ]] && ! ${has_sched} && cmd+=(--concurrency 1 --replicas 1)
[[ -n "${NUM_SEQUENCES}" ]] && cmd+=(--episodes "${NUM_SEQUENCES}")
[[ -n "${OUTPUT_DIR}" ]] && cmd+=(--output-dir "${OUTPUT_DIR}")
if ! ${has_runtime}; then
  if [[ -n "${RUNTIME}" ]]; then
    cmd+=(--runtime "${RUNTIME}")
  elif [[ -f "${STARVLA_DIR}/calvin/benchmark-manifest.json" ]]; then
    cmd+=(--runtime "${STARVLA_DIR}/calvin")
  fi
fi

exec "${cmd[@]}" "$@"
