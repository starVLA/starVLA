#!/usr/bin/env bash
# Launch StarRUA SFT with the optional verl FSDP2 and Ulysses backend.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the pretrained model directory or Hugging Face model ID}"
: "${DATA_INDEX:?Set DATA_INDEX to the rollout or token-cache JSONL}"
: "${RUN_DIR:?Set RUN_DIR to a dedicated output directory}"
gpus=${GPUS:-8}
nodes=${NNODES:-1}
max_length=${MAX_LENGTH:-164096}
sp=${SP_SIZE:-$gpus}
batch=${BATCH:-8}
for number in "$nodes" "$gpus" "$sp" "$batch" "$max_length"; do
    if ! [[ $number =~ ^[1-9][0-9]*$ ]]; then
        echo "NNODES, GPUS, SP_SIZE, BATCH and MAX_LENGTH must be positive integers" >&2
        exit 2
    fi
done
world_size=$((nodes * gpus))
if (( world_size % sp || batch % (world_size / sp) )); then
    echo "SP_SIZE must divide NNODES*GPUS and BATCH must divide evenly across data-parallel replicas" >&2
    exit 2
fi
if [[ ${DATA_FORMAT:-cached} != cached && $DATA_FORMAT != rollout ]]; then
    echo "DATA_FORMAT must be cached or rollout" >&2
    exit 2
fi
rendezvous=(--standalone)
hydra_dir="$RUN_DIR/hydra"
if (( world_size > 1 )); then
    hydra_dir+='/rank-${oc.env:RANK}'
fi
if (( nodes > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 host for a multi-node run}"
    : "${NODE_RANK:?Set NODE_RANK to the zero-based rank of this host}"
    if ! [[ $NODE_RANK =~ ^(0|[1-9][0-9]*)$ ]] || (( NODE_RANK >= nodes )); then
        echo "NODE_RANK must be in [0, $((nodes - 1))]" >&2
        exit 2
    fi
    rendezvous=(--node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}")
fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH DATA_INDEX
export TOKENIZERS_PARALLELISM=false
exec python -m torch.distributed.run "${rendezvous[@]}" --nnodes="$nodes" --nproc_per_node="$gpus" -m starVLA.training.train_starRUA \
    --config_yaml "$repo/starVLA/config/training/starrua_sequence_parallel.yaml" \
    engine.fsdp_size="$gpus" engine.ulysses_sequence_parallel_size="$sp" data.train_batch_size="$batch" \
    data.format="${DATA_FORMAT:-cached}" \
    data.max_length="$max_length" data.max_token_len_per_gpu="$(( (max_length + sp - 1) / sp ))" \
    trainer.experiment_name="$(basename "$RUN_DIR")" trainer.total_training_steps="${STEPS:-null}" \
    trainer.nnodes="$nodes" trainer.n_gpus_per_node="$gpus" \
    trainer.default_local_dir="$RUN_DIR/ckpt" hydra.run.dir="$hydra_dir" "$@"
