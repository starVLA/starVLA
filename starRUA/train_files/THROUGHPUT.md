# Large-batch SFT throughput on eight GPUs

The first study compares large-batch recipes for Qwen3.5-9B. A [separate eight-GPU study](#scaling-to-a-moe-backbone) compares two FSDP2 recipes for Qwen4-35B-A3B. For the smaller baseline or the multi-node launch procedure, see the [two-GPU comparison](../README.md#two-gpu-throughput-on-libero-rollouts) and the [sequence-parallel guide](SEQUENCE_PARALLEL.md#run-sequence-parallel-sft-on-multiple-nodes).

## Experimental setting

- **Model and node.** Full-parameter SFT of Qwen3.5-9B on one eight-GPU H200 NVLink node. Each device reported 140.4 GiB of memory. The container had a 960 GiB host-memory limit. The runs used PyTorch 2.14.0, CUDA 13.0, Transformers 5.22.2 and Accelerate 1.15.0.
- **Workload.** All recipes read the same 512 distinct multi-turn LIBERO rollouts from raw JSONL, including 7,748 camera images. Each rollout contained 7,286–12,288 input tokens. One pass covered 5,307,838 input tokens and 2,722,978 supervised next tokens. Image tokens count toward input length. Selected assistant replies contribute to the loss.

## What we wanted to find

The target was a large **effective global batch** with useful supervised tokens per second and enough memory for a batch of near-limit trajectories. Global batch counts complete trajectories per optimizer update. It can grow by fitting more trajectories in a device microbatch, packing trajectories across a sequence-parallel group, or accumulating gradients over multiple microbatches. We compared the time each recipe took to process the same trajectories.

## Throughput on the same 512 trajectories

| Recipe | Global batch | Seconds/pass | Input tokens/s | Supervised tokens/s | Peak GPU GiB | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerate DDP, 1 trajectory/GPU | 8 | 180.97 | 29,329 | 15,046 | 129.7 | 49.3 |
| Accelerate DDP, 1 trajectory/GPU × 8 accumulation steps | 64 | 156.81 | 33,849 | 17,365 | 137.1 | 54.6 |
| verl FSDP2, Ulysses SP2 | 64 | 266.03 | 19,952 | 10,236 | 63.9 | 540.0 |
| verl FSDP2, Ulysses SP2 | 128 | 261.49 | 20,299 | 10,413 | 101.2 | 919.5 |

**At the same global batch of 64**, DDP with eight accumulation steps delivered **17,365 supervised tokens/s**, 70% more than the 10,236 from verl SP2. DDP synchronized gradients once per eight local microbatches and used 137.1 GiB/GPU, leaving about 3.3 GiB. The sharded recipe used 63.9 GiB/GPU. For trajectories with this length distribution, DDP accumulation is the fastest measured option when device memory permits.

With verl, **batch 64** used four sequence-parallel groups of two GPUs. Each group packed 16 trajectories per update. At **batch 128**, each group packed 32. Doubling the batch saved 4.54 seconds on the timed pass (1.74% more tokens/s) and increased peak host memory by 379.5 GiB. Batch 64 left 420 GiB of host headroom, compared with 40.5 GiB at batch 128. For this node and workload, batch 64 is the better starting point for the offloaded recipe. These are single timed passes. Model quality was outside the measurement. Host sampling for the DDP batch-8 run began after startup.

## What fits when trajectories approach the length limit?

The 12,288-token stress tests used trajectories of 11,830–12,288 tokens. DDP completed eight updates with one trajectory per GPU (global batch 8, 129.8 GiB/GPU). Two trajectories per GPU (global batch 16) exhausted GPU memory on the second update when cross-entropy requested another 22.66 GiB. DDP at global batch 64, with one trajectory per GPU and eight accumulation steps, completed two updates over the near-limit set. All eight ranks processed eight microbatches per update, including a 12,288-token trajectory, and peak device memory reached 137.4 GiB. With verl SP2, batch 32 and batch 128 each completed two updates. At batch 128, 256 distinct near-limit trajectories brought peak usage to 111.0 GiB/GPU.

At a 16,384-token limit, the SP comparison used the same 32 trajectories of 15,881–16,384 tokens. Each configuration repeated the same batch three times. The rates below use the last two updates.

| Global batch 32 | Parallel groups | Input tokens/s | Supervised tokens/s | Peak GPU GiB |
| --- | --- | ---: | ---: | ---: |
| FSDP2 across 8 GPUs, SP2 | 4 groups of 2 GPUs | 18,771 | 9,246 | 53.6 |
| FSDP2 across 8 GPUs, SP4 | 2 groups of 4 GPUs | 17,150 | 8,447 | 54.6 |

SP2 was faster at this length and batch. DDP at global batch 8 also completed four updates on those 32 trajectories, reaching 138.3 GiB/GPU. That left about 2 GiB of device memory on this node. The longest production trajectory and the host-memory limit both affect which recipe fits.

## Running the measured recipes

Both recipes use the StarRUA training entry point and average loss over the supervised tokens in an update. The DDP example uses BF16 weights, SDPA and the standard causal-LM output head. The verl recipe uses FSDP2 with FP32 parameter and AdamW shards, BF16 compute, FlashAttention 2, a chunked output head, sequence packing, and CPU offload for optimizer state and eligible saved activations. The rate differences include all of these choices. [DDP recipe](config/qwen35.yaml) · [verl recipe](../../starVLA/config/training/starrua_sequence_parallel.yaml)

Run from the repository root. Export `MODEL_PATH` for the base model and `DATA_INDEX` for the raw rollout JSONL, with readable image paths. The update counts below assume 512 rows. Both commands use one process per GPU and zero data-loader workers per process. [Rollout format](../README.md#rollout-format) · [Backend installation](SEQUENCE_PARALLEL.md#launch-a-training-job)

```bash
mkdir -p results
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export STARVLM_MODEL="$MODEL_PATH" ROLLOUT_JSONL="$DATA_INDEX"
native_dir=$(mktemp -d "$PWD/results/starrua-ddp-XXXXXXXX")
WANDB_MODE=disabled torchrun --standalone --nproc-per-node=8 --module starVLA.training.train_starRUA \
  --config_yaml starRUA/train_files/config/qwen35.yaml \
  datasets.vlm_data.model_max_length=12288 datasets.vlm_data.per_device_batch_size=1 \
  datasets.vlm_data.num_workers=0 trainer.gradient_accumulation_steps=1 \
  trainer.max_train_steps=128 trainer.save_interval=100000 run_root_dir="$native_dir"

export RUN_DIR=$(mktemp -d "$PWD/results/starrua-sp2-XXXXXXXX")
DATA_FORMAT=rollout GPUS=8 SP_SIZE=2 BATCH=64 MAX_LENGTH=12288 STEPS=16 \
  bash starRUA/train_files/train_sequence_parallel.sh \
  data.max_token_len_per_gpu=98304 data.use_dynamic_bsz=true data.num_workers=0 \
  trainer.total_epochs=2 trainer.resume_mode=disable
```

For the matched DDP batch-64 run, keep one trajectory per GPU, set `trainer.gradient_accumulation_steps=8` and `trainer.max_train_steps=16`, and use a fresh output directory. Its effective batch is `8 GPUs × 1 trajectory × 8 accumulation steps = 64`.

The verl token budget is per GPU for a packed microbatch. Batch 64 needs room for 16 near-limit trajectories across each SP2 pair, giving `16 × 12,288 / 2 = 98,304` tokens per GPU. For batch 128, set `BATCH=128`, `STEPS=8` and `data.max_token_len_per_gpu=196608`. When measuring throughput with the public launchers, time the second pass through its last optimizer update. The launchers also save model outputs.

## Scaling to a MoE backbone

Qwen4-35B-A3B is the MoE example. The runs used one eight-GPU H200 NVLink node, with 140.4 GiB per GPU and a 960 GiB host-memory limit. Both recipes use BF16 model compute, FSDP2 across eight ranks and a global batch of eight complete trajectories, with one trajectory per GPU. The Qwen4 verl recipe runs at SP1. Use Qwen4 token and image caches for either recipe. [Model and data setup](qwen4/README.md)

Expert routing limits the number of experts used per token. Training capacity still depends on the expert weights and optimizer state, the length of the trajectories, and large model-specific weights. Qwen4 uses an N-gram embedding table to add features derived from adjacent tokens. The table alone takes about 38 GiB in BF16. Its storage and communication depend on how the backend performs the lookup.

### Qwen4 backend differences

| Training detail | [Native `qwen4_fsdp2`](config/qwen4.yaml) | [`verl` with FSDP2](config/qwen4_verl.yaml) |
| --- | --- | --- |
| N-gram lookup | Each rank owns about 4.8 GiB of BF16 rows. Ranks exchange lookup IDs and the requested vectors. | Each rank temporarily all-gathers the full table for forward lookup. The adapter skips the backward weight gather and excludes the N-gram layer from activation recomputation. |
| Parameter and optimizer placement | Model shards stay on GPUs. The optimizer transfers gradients in chunks and updates FP32 master weights and AdamW moments on the host. | FSDP2 offloads parameter and gradient shards to the host. PyTorch fused AdamW updates FP32 weights and moments on the host. |
| Output head and loss | Liger fused cross-entropy projects only positions with supervised targets. The Qwen4 loop divides the summed loss by the global target count. | The fused projection returns next-token log probabilities for the full trajectory. The verl SFT loop applies the assistant-token mask and divides by the global target count. |
| Training and checkpoints | The StarRUA Qwen4 training loop writes its own sharded checkpoints. | The standard verl training loop uses the verl checkpoint manager. |

Both recipes offload saved activations for trajectories longer than 32,768 tokens. Parameter gathers and the remaining live activations still determine the GPU peak. [Native model](qwen4/model.py) · [Row-sharded lookup](qwen4/row_embedding.py) · [verl model adapter](qwen4/verl_model.py) · [FSDP2 CPU offload](https://docs.pytorch.org/docs/2.14/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.CPUOffloadPolicy)

### Eight-GPU measurements

These are the first eight updates from the same frozen LIBERO index of 4,640 rows. Each recipe used its own sampler order. The timings start after model loading and exclude full checkpoint writes.

| Qwen4 recipe | Global batch | Seconds | Input tokens/s | Supervised tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Native FSDP2 | 8 | 380 | 3,003 | 1,924 |
| verl FSDP2, SP1 | 8 | 624 | 1,934 | 1,279 |

The native run delivered about 1.5× the supervised-token throughput in these short runs. In a separate matched batch, both recipes completed one update in about 295–296 seconds. That batch contained the 152,644-token longest trajectory and seven short ones, with 214,497 input tokens and 165,906 supervised tokens in total. All eight ranks showed weight changes with each backend.

### How to scale the recipe

1. **Start with one full trajectory per GPU.** Use the native recipe as the measured throughput baseline and the verl recipe when testing the shared training backend. Start at global batch 8 and use `trainer.validate_longest=true` to run the native boundary check. For verl, use the same eight rows in a test index and set `trainer.total_training_steps=1` and `optim.lr_warmup_steps=0` for the validation update. [Launch instructions](qwen4/README.md#run-from-the-repository-root) · [verl launch](qwen4/README.md#train-with-verl-fsdp2)
2. **Measure a fixed batch order.** Include representative batches, the longest individual trajectory and a batch with several long trajectories. Measure input and supervised tokens per second after warm-up. Record the highest GPU memory across ranks and host memory after the optimizer state is allocated. Time checkpoint writes separately.
3. **Raise one limit at a time.** Increase the global batch only after the target length and a batch of long trajectories fit with memory headroom. The tested native recipe uses one trajectory per rank on a single node. The Qwen4 verl measurements use SP1. Treat larger batches, more nodes and additional parallelism as separate benchmarks for the chosen model.
