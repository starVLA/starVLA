#!/usr/bin/env bash
set -euo pipefail

# Optional fast RoboTwin 2.0 evaluation launcher powered by RoboScope Kit (default K1/G1, autotune off).
# Accepts -m/--mode and -c/--ckpt (or ROBOTWIN_MODE/CKPT env vars); all remaining arguments pass to `roboscope eval`.
# The primary WebSocket launcher remains untouched at examples/simBenchmarks/Robotwin/eval_files/start_eval.sh.

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
ROBOSCOPE_BIN="${ROBOSCOPE_BIN:-roboscope}"
STARVLA_PYTHON="${STARVLA_PYTHON:-}"
MODE="${ROBOTWIN_MODE:-demo_clean}"
CKPT="${CKPT:-}"
RUNTIME="${RUNTIME:-}"
AUTOTUNE="${AUTOTUNE:-0}"

extra_args=()
while (( $# > 0 )); do
  case "$1" in
    -m|--mode)
      (( $# >= 2 )) || { echo "Error: $1 requires a value." >&2; exit 2; }
      MODE="$2"; shift 2 ;;
    --mode=*) MODE="${1#*=}"; shift ;;
    -c|--ckpt)
      (( $# >= 2 )) || { echo "Error: $1 requires a value." >&2; exit 2; }
      CKPT="$2"; shift 2 ;;
    --ckpt=*) CKPT="${1#*=}"; shift ;;
    --autotune) AUTOTUNE=1; shift ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

if [[ -z "${CKPT}" ]]; then
  echo "Usage: bash $0 -m demo_clean -c <ckpt_path> [roboscope eval args...]" >&2
  exit 1
fi

policy_args=()
[[ -n "${STARVLA_PYTHON}" ]] && policy_args+=("${STARVLA_PYTHON}")
policy_args+=("${STARVLA_DIR}/examples/modelExtensions/RoboScope-Kit/robotwin/roboscope_robotwin_policy.py")
[[ "${ROBOTWIN_USE_BF16:-1}" == "0" ]] && policy_args+=(--no-bf16)
[[ -n "${UNNORM_KEY:-}" ]] && policy_args+=(--unnorm-key "${UNNORM_KEY}")
# CONFIG_OVERRIDE: space-separated KEY=VALUE OmegaConf overrides applied to the checkpoint config.
for override in ${CONFIG_OVERRIDE:-}; do policy_args+=(--config-override "${override}"); done
printf -v policy_cmd '%q ' "${policy_args[@]}"

cmd=("${ROBOSCOPE_BIN}" eval robotwin "${MODE}" --checkpoint "${CKPT}" --policy "${policy_cmd% }")

has_sched=false
has_runtime=false
for arg in ${extra_args[@]+"${extra_args[@]}"}; do
  case "${arg}" in
    --quick-test|--concurrency|--concurrency=*|--replicas|--replicas=*|--autotune-strategy|--autotune-strategy=*) has_sched=true ;;
    --runtime|--runtime=*) has_runtime=true ;;
  esac
done

[[ "${AUTOTUNE}" != "1" ]] && ! ${has_sched} && cmd+=(--concurrency 1 --replicas 1)
if ! ${has_runtime}; then
  if [[ -n "${RUNTIME}" ]]; then
    cmd+=(--runtime "${RUNTIME}")
  elif [[ -f "${STARVLA_DIR}/robotwin/benchmark-manifest.json" ]]; then
    cmd+=(--runtime "${STARVLA_DIR}/robotwin")
  fi
fi

exec "${cmd[@]}" ${extra_args[@]+"${extra_args[@]}"}
