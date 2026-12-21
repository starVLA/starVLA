#!/usr/bin/env bash
# Preserve upstream /health and /act contracts, including the SIMPLE numpy wire format.
set -euo pipefail
: "${OPENLAMBDA_ROOT:?Set OPENLAMBDA_ROOT}"
: "${LAMBDA0_PYTHON:?Set LAMBDA0_PYTHON}"
exec "$LAMBDA0_PYTHON" "$OPENLAMBDA_ROOT/scripts/serve.py" "$@"
