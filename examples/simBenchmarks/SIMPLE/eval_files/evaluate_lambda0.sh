#!/usr/bin/env bash
# Forward all benchmark options to the pinned upstream evaluator in SIMPLE's env.
set -euo pipefail
: "${OPENLAMBDA_ROOT:?Set OPENLAMBDA_ROOT to the pinned openlambda checkout}"
: "${SIMPLE_PYTHON:?Set SIMPLE_PYTHON to the simulator Python}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export SIMPLE_DISABLE_TUI=1
exec "$SIMPLE_PYTHON" "$OPENLAMBDA_ROOT/scripts/eval_simple.py" "$@"
