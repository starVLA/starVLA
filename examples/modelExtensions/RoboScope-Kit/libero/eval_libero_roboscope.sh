#!/usr/bin/env bash
set -euo pipefail

# Optional fast LIBERO evaluation launcher powered by RoboScope Kit (default K1/G1, autotune off).
# Set AUTOTUNE=1 or pass `roboscope eval` flags (e.g. --concurrency K --replicas G --cuda-mps) as arguments.
# The primary WebSocket launcher remains untouched at examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh.

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
ROBOSCOPE_BIN="${ROBOSCOPE_BIN:-roboscope}"
STARVLA_PYTHON="${STARVLA_PYTHON:-}"
CKPT="${CKPT:-}"
TASK_SUITE_NAME="${TASK_SUITE_NAME:-}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-}"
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
policy_args+=("${STARVLA_DIR}/examples/modelExtensions/RoboScope-Kit/libero/roboscope_libero_policy.py")
[[ "${USE_BF16:-1}" == "0" ]] && policy_args+=(--no-bf16)
[[ -n "${UNNORM_KEY:-}" ]] && policy_args+=(--unnorm-key "${UNNORM_KEY}")
if [[ -n "${USE_CANONICAL_FORWARD:-}" ]]; then
  if [[ "${USE_CANONICAL_FORWARD}" != "true" && "${USE_CANONICAL_FORWARD}" != "false" ]]; then
    echo "USE_CANONICAL_FORWARD must be 'true' or 'false' when set; got '${USE_CANONICAL_FORWARD}'." >&2
    exit 2
  fi
  policy_args+=(--config-override "framework.action_model.diffusion_model_cfg.use_canonical_forward=${USE_CANONICAL_FORWARD}")
fi
# CONFIG_OVERRIDE: space-separated KEY=VALUE OmegaConf overrides applied to the checkpoint config.
for override in ${CONFIG_OVERRIDE:-}; do policy_args+=(--config-override "${override}"); done
printf -v policy_cmd '%q ' "${policy_args[@]}"

cmd=("${ROBOSCOPE_BIN}" eval libero)
if [[ -n "${TASK_SUITE_NAME}" ]]; then
  read -r -a suites <<< "${TASK_SUITE_NAME}"
  cmd+=("${suites[@]}")
fi
cmd+=(--checkpoint "${CKPT}" --policy "${policy_cmd% }")

has_sched=false
has_runtime=false
for arg in "$@"; do
  case "${arg}" in
    --quick-test|--concurrency|--concurrency=*|--replicas|--replicas=*|--autotune-strategy|--autotune-strategy=*) has_sched=true ;;
    --runtime|--runtime=*) has_runtime=true ;;
  esac
done

[[ "${AUTOTUNE}" != "1" ]] && ! ${has_sched} && cmd+=(--concurrency 1 --replicas 1)
[[ -n "${NUM_TRIALS_PER_TASK}" ]] && cmd+=(--episodes "${NUM_TRIALS_PER_TASK}")
[[ -n "${OUTPUT_DIR}" ]] && cmd+=(--output-dir "${OUTPUT_DIR}")
if ! ${has_runtime}; then
  if [[ -n "${RUNTIME}" ]]; then
    cmd+=(--runtime "${RUNTIME}")
  elif [[ -f "${STARVLA_DIR}/libero/benchmark-manifest.json" ]]; then
    cmd+=(--runtime "${STARVLA_DIR}/libero")
  fi
fi

exec "${cmd[@]}" "$@"
