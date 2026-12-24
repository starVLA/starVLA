# Sourced by PEAR's eval recipes, which set ROOT to their own checkout.
# The archived 9B recipe shares the Qwen family parser and hardware settings.
if (( ${SPECULATIVE_TOKENS:-0} > 0 )); then
    DRAFT_MODEL=${DRAFT_MODEL:-$WORK_DIR/models/Qwen3.5-9B}
fi
source "$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh"
MODEL_REPO=Qwen/Qwen3.5-9B
MODEL_REVISION=main
