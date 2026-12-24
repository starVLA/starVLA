# Qwen4 RUA SFT

The Qwen4 example uses the same StarRUA training entry point as the Qwen3.5 examples. The recipe selects the Qwen4 sparse-attention and MoE implementation, sharded N-gram embedding, PyTorch FSDP2 and an AdamW optimizer with FP32 master weights and moments on the host. Eight GPUs process eight complete trajectories per update. Each rank computes a sum of assistant-token losses, and the update is normalized by the number of supervised tokens across all eight ranks. [Training entry point](../../../starVLA/training/train_starRUA.py) · [Qwen4 recipe](../config/qwen4.yaml)

## Data and schedule

The LIBERO index contains 4,639 distinct successful trajectories from 30 tasks across Goal, Spatial and Object. They contain 45,590 turns and 91,180 images. A repeated trajectory fills the last global batch. Each pass over the 4,640 index rows takes 580 updates and includes 90,875,998 input tokens and 60,625,308 supervised tokens with the Qwen4 processor. Three epochs take 1,740 updates. The example follows two cosine stages, one epoch followed by two epochs, with a fresh warm-up at step 581. The warm-ups span 17 and 34 updates, respectively.

Use a frozen Qwen4 index. Each JSONL row provides a `uid`, `row_path`, `tokens_path`, `frames`, `base_tokens` and `supervised_tokens`. The rollout holds the replay-verified messages and images. The cache contains Qwen4 token IDs, a boolean assistant loss mask, the frame count and the source digest. The shared cached rollout loader expands one placeholder per frame in this index using the processor's visual grid. Indices with `tokens` and `loss_tokens` already contain expanded image spans. The loader verifies their widths against the grid. The Qwen4 recipe converts the resulting assistant mask to labels and selects the historical batch order. Use caches produced with the tokenizer for the chosen model. [Shared cached rollout loader](../../../starVLA/dataloader/agentic_dataset/cached_rollout.py) · [Qwen4 batch inputs and sampling](data.py)

## Run from the repository root

Use the Qwen4-35B-A3B checkpoint with its tokenizer and image processor. The tested runtime uses PyTorch 2.14.0 with CUDA 13.0, a Qwen4-capable Transformers 5.26 development snapshot, NeMo AutoModel's sparse FA4 attention implementation, FlashAttention 4, FLA and Liger Kernel. The checkpoint includes custom tokenizer and processor code. Use a trusted model directory. If the compatible Transformers or NeMo modules are provided as source trees, include their Python package roots on `PYTHONPATH`.

```bash
export MODEL_PATH="$PWD/models/Qwen4-35B-A3B"
export DATA_INDEX="$PWD/data/libero-qwen4/train.jsonl"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p results
export RUN_DIR=$(mktemp -d "$PWD/results/starrua-qwen4-XXXXXXXX")
smoke_dir=$(mktemp -d "$PWD/results/starrua-qwen4-smoke-XXXXXXXX")
recipe=starRUA/train_files/config/qwen4.yaml

RUN_DIR="$smoke_dir" torchrun --standalone --nproc-per-node=8 --module starVLA.training.train_starRUA \
  --config_yaml "$recipe" trainer.validate_longest=true

torchrun --standalone --nproc-per-node=8 --module starVLA.training.train_starRUA \
  --config_yaml "$recipe"
```

The validation update combines the longest trajectory and seven short trajectories. It records the global token counts, gradient norm and number of ranks with changed BF16 weights in `$smoke_dir/training-metrics.jsonl`. The full run starts from the base checkpoint. It writes `training-metrics.jsonl` and saves all eight model and optimizer shards plus their FP32 masters every 100 updates and at epoch boundaries. Relaunch with the same full-run directory and recipe to resume from its latest complete checkpoint. A complete checkpoint for this model occupies about 730 GiB. The recipe keeps epoch checkpoints and recent recovery checkpoints.

To export the final model, run the CPU merger after the step-1740 checkpoint is complete. It reconstructs the trained tensors across ranks and copies the inference-only MTP weights from the base model.

```bash
python -m starRUA.train_files.qwen4.export_checkpoint \
  --base "$MODEL_PATH" --checkpoint "$RUN_DIR/checkpoints/step-1740" --out "$RUN_DIR/final_model"
```

## Train with verl FSDP2

The [verl recipe](../config/qwen4_verl.yaml) uses the standard verl SFT trainer, FSDP2 engine, AdamW, and checkpoint manager. It consumes the same cached rollouts through `VerlRolloutDataset`. The [Qwen4 model integration](verl_model.py) computes native multimodal positions and exposes token log probabilities to verl. verl applies the assistant-token mask and normalizes the loss across GPUs.

Use the Qwen4-capable environment above and install the [StarRUA build of verl](../verl/install.sh). Pass `--no-deps` when the prepared environment already contains the compatible Qwen4 Transformers build. The recipe uses one whole trajectory per rank and built-in FSDP2 CPU offload. For trajectories longer than 32,768 tokens, saved activations move to host memory. Gradient checkpointing skips the decoder layer that owns the N-gram table so that its weight does not need to be gathered again to recompute that layer. The allocator settings limit the host memory cached for offloaded tensors. The optimizer uses PyTorch fused AdamW with FP32 weights and moments on the host.

```bash
export MODEL_PATH="$PWD/models/Qwen4-35B-A3B"
export DATA_INDEX="$PWD/data/libero-qwen4/train.jsonl"
export RUN_DIR="$PWD/results/starrua-qwen4-verl"
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_cached_size_mb:32,pinned_max_round_threshold_mb:4
torchrun --standalone --nproc-per-node=8 --module starVLA.training.train_starRUA \
  --config_yaml starRUA/train_files/config/qwen4_verl.yaml
```

The recipe uses a global batch of eight and saves a verl checkpoint at each epoch boundary. It retains the latest checkpoint.
