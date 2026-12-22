# Long-trajectory SFT with StarRUA

StarRUA trains on recorded robot interactions. Long trajectories can contain dozens of observations and thousands of supervised tokens spread across several assistant replies. The same StarRUA entry point used for native SFT reads `backend: verl` from this recipe and starts the verl SFT loop on each worker. This guide uses Qwen3.5-9B as the example backbone. The model-specific integration in this recipe handles its image grids, packed attention and recurrent layers. [StarRUA training guide](../README.md) · [Launch script](train_sequence_parallel.sh) · [Training configuration](../../starVLA/config/training/starrua_sequence_parallel.yaml)

## Launch a training job

Run from the StarVLA root in a CUDA training environment. Install the optional backend into that environment on each node. The installer builds the selected upstream verl revision with the SFT compatibility changes maintained here. Set `VERL_SOURCE` to a local upstream Git repository containing that revision for an offline source build. For the Qwen3.5 example, prepare the CUDA libraries before installing verl. The H4 environment uses PyTorch 2.14.0 with CUDA 13.0, Transformers 5.22.2, FlashAttention 2.8.4 and flash-linear-attention 0.5.2. [Backend installer](verl/install.sh) · [Compatibility changes](verl/qwen35-sft.patch)

```bash
bash starRUA/train_files/verl/install.sh

export MODEL_PATH="$PWD/models/Qwen3.5-9B"
export DATA_INDEX="$PWD/data/robot_rollouts.jsonl"
mkdir -p results
export RUN_DIR=$(mktemp -d "$PWD/results/starrua-long-XXXXXXXX")

torchrun --standalone --nproc-per-node=2 --module starVLA.training.train_starRUA \
    --config_yaml starVLA/config/training/starrua_sequence_parallel.yaml \
    engine.fsdp_size=2 engine.ulysses_sequence_parallel_size=2 \
    data.format=rollout data.train_batch_size=4 \
    data.max_length=32768 data.max_token_len_per_gpu=16384 \
    trainer.default_local_dir="$RUN_DIR/ckpt" hydra.run.dir="$RUN_DIR/hydra/rank-\${oc.env:RANK}"
```

The two workers form one sequence-parallel group and process four trajectories per optimizer update. The arguments after the recipe use verl's Hydra overrides. `train_sequence_parallel.sh` launches the same StarRUA module and translates environment variables into these overrides. To use it for the example above, choose a fresh output directory for the second run.

```bash
export RUN_DIR=$(mktemp -d "$PWD/results/starrua-long-XXXXXXXX")
export DATA_FORMAT=rollout
GPUS=2 SP_SIZE=2 BATCH=4 MAX_LENGTH=32768 \
    bash starRUA/train_files/train_sequence_parallel.sh
```

- **Input.** With `data.format=rollout` (`DATA_FORMAT=rollout` in the launcher), each JSONL line contains a `uid`, chronological `messages` and optional `supervise` indices. Relative image paths resolve against the JSONL file's directory. The loader tokenizes with the model's processor and selects the target assistant turns. [Rollout format and example](../README.md#rollout-format)
- **Cached input.** Set `data.format=cached` (`DATA_FORMAT=cached` in the launcher) and point `DATA_INDEX` to a frozen training index. Its rows reference saved tokens and masks plus image files, tar offsets or preprocessed visual tensors. All nodes must be able to read the referenced paths. Use a cache created for the model's tokenizer, chat template and image processor. The loader checks trajectory length, target counts, image placeholder spans and visual grids. [Cached trajectory loader](../../starVLA/dataloader/agentic_dataset/cached_rollout.py)
- **Training budget.** `MAX_LENGTH` is the limit on input tokens per trajectory, including image placeholders. Choose it together with the GPU count and available memory. `BATCH` is the global number of trajectories per optimizer update. Training defaults to one epoch. The loader drops the final incomplete global batch, so provide at least `BATCH` rows. Set `STEPS=1` to cap a smoke run at one update. In the commands above, verl writes checkpoints beneath `$RUN_DIR/ckpt`.

## Reuse a frozen holdout index

For a dataset built with the holdout recipe, `DATA_ROOT` is the directory containing `train.jsonl`, `selection.json` and `READY.json`. The holdout launcher checks their fingerprints and reads the recorded global batch and update count. Activate the same training environment and set `MODEL_PATH` and `RUN_DIR` as above.

```bash
export DATA_ROOT=./data/holdout
GPUS=2 EPOCHS=1 bash starRUA/train_files/agentic_mix/launch_holdout.sh --check
GPUS=2 EPOCHS=1 bash starRUA/train_files/agentic_mix/launch_holdout.sh
```

The historical source adapters read downloaded dataset snapshots and their success manifests. `STARRUA_DATASETS` selects their source directory, `STARRUA_MIX_ROOT` selects the output directory and `MODEL_PATH` selects the local processor checkpoint. EmbodiedBench and YAM also use `LIBERO_LONG_BDDL` for the held-out task definitions. [Guava and CaPtain](agentic_mix/guava_captain.py) · [EmbodiedBench and YAM](agentic_mix/eb_yam.py) · [Prepare and freeze a mixed index](agentic_mix/prepare.py)

<a name="how-the-gpus-share-the-work"></a>

## Run sequence-parallel SFT on multiple nodes

This example runs Qwen3.5-9B on two nodes with eight GPUs each. On **both nodes**, activate the same training environment and open the repository root. Set `MASTER_ADDR` to a hostname or IP for node 0 that both nodes can reach. Use the same available port, model, rollout index and shared output directory on both nodes. Choose a fresh run directory once for the whole job.

```bash
export MASTER_ADDR=trainer-0 MASTER_PORT=29500
export NNODES=2 GPUS=8 SP_SIZE=8 BATCH=64 MAX_LENGTH=32768
export MODEL_PATH="$PWD/models/Qwen3.5-9B"
export DATA_FORMAT=rollout DATA_INDEX="$PWD/data/robot_rollouts.jsonl"
export RUN_DIR="$PWD/results/starrua-two-node-01"
```

Start one launcher per node. Both launchers must be running for training to begin.

**Node 0** (the host named by `MASTER_ADDR`)

```bash
NODE_RANK=0 bash starRUA/train_files/train_sequence_parallel.sh
```

**Node 1**

```bash
NODE_RANK=1 bash starRUA/train_files/train_sequence_parallel.sh
```

The launcher starts eight workers per node. FSDP2 shards model state across each node's eight GPUs. With `SP_SIZE=8`, those GPUs also form one Ulysses group and split each trajectory along its sequence dimension. Each node processes 32 of the 64 trajectories per optimizer update. To use more nodes with this layout, set `NNODES` on every node, assign consecutive node ranks starting at zero and choose a global batch divisible by the number of nodes. [Launch script](train_sequence_parallel.sh) · [Engine configuration](../../starVLA/config/training/starrua_sequence_parallel.yaml)

<details>
<summary>How sequence parallelism changes the batch layout</summary>

With a different `SP_SIZE`, the number of groups is `NNODES × GPUS / SP_SIZE`. Each group processes an equal share of the global batch. The trainer forms microbatches by input length and computes loss on supervised assistant tokens. Ulysses exchanges token and head partitions for attention, and the Qwen3.5 integration exchanges the context its linear-attention layers need. Activation checkpointing saves memory by recomputing intermediate activations during backpropagation.

</details>

## Two-GPU validation on H200 GPUs

The current backend ran one training step, including forward and backward passes, on a **152,696-token trajectory with 66 camera frames**. The run used Qwen3.5-9B, FSDP2 and Ulysses SP2 on two H200 GPUs. The cached training mask contained 131,874 target tokens. The 32,768-token launch example above needs a higher length limit and per-GPU token budget for a trajectory this long. For timing on repeated updates and memory usage near the length limit, see the [eight-GPU benchmark](THROUGHPUT.md#what-fits-when-trajectories-approach-the-length-limit).

| Current backend, one training step | Input tokens | Loss | Gradient norm | Peak allocated GPU memory (GiB) | Peak reserved GPU memory (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two cached trajectories | 18,397 | 0.971258 | 10.8043 | 87.70 | 90.86 |
| Two raw JSONL rollouts, 28 camera frames | 29,629 | 0.991977 | 8.0907 | 87.70 | 90.94 |
| One complete long trajectory | 152,696 | 1.010039 | 8.5082 | 87.70 | 92.46 |

Peak allocated memory measures live tensor allocations. Peak reserved memory includes blocks retained by the allocator for reuse. The three allocated peaks span only 32 KiB and all round to 87.70 GiB. The logs record a gradient norm and a learning rate of zero at step 1.
