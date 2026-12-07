# starMoE

starMoE brings together StarVLA robot policies that pair a mixture-of-experts (MoE) vision-language backbone with the continuous `QwenOFT` action head. The released Qwen3-VL policies cover LIBERO and Bridge/RT-1. The Qwen4 example below shows how to train on all four LIBERO suites.

## Released Qwen3-VL-30B-A3B-OFT policies

Both policies were initialized from `Qwen/Qwen3-VL-30B-A3B-Instruct` and fine-tuned end to end. The backbone routes each token to eight of 128 experts in each MoE layer. The scores below are the model cards' results for the released checkpoints.

### Qwen3-VL-30B-A3B-OFT-LIBERO

| Policy detail | Value |
|---|---|
| Training data | LIBERO-Spatial, LIBERO-Object, LIBERO-Goal and LIBERO-10 (`libero_all`) |
| Released checkpoint | [Step 50,000 on Hugging Face](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO) |
| Actions per prediction | 8 |
| Action representation | 7-D `delta_qpos` |

#### LIBERO results at step 50,000

Each suite covers ten tasks with 50 episodes per task. The reported average gives each suite equal weight. [LIBERO evaluation protocol and results](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO#libero-evaluation)

| Suite | Successful / evaluated | Success rate |
|---|---:|---:|
| LIBERO-Spatial | 477 / 500 | 95.40% |
| LIBERO-Object | 495 / 500 | 99.00% |
| LIBERO-Goal | 487 / 500 | 97.40% |
| LIBERO-10 | 455 / 500 | 91.00% |
| **All four suites** | **1,914 / 2,000** | **95.70%** |

### Qwen3-VL-30B-A3B-OFT-Bridge-RT1

| Policy detail | Value |
|---|---|
| Training data | OXE Bridge and RT-1 (`bridge_rt_1`) |
| Released checkpoint | [Step 40,000 on Hugging Face](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-Bridge-RT1) |
| Actions per prediction | 16 |
| Action representation | 7-D `delta_ee` |

#### SimplerEnv WidowX Bridge results at step 40,000

The Bridge/RT-1 policy was evaluated on four WidowX tasks with 24 object variations per task. [SimplerEnv evaluation protocol and results](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-Bridge-RT1#simplerenv-evaluation)

| Task | Successful / evaluated | Success rate |
|---|---:|---:|
| Stack the green cube on the yellow cube | 1 / 24 | 4.17% |
| Put the carrot on the plate | 11 / 24 | 45.83% |
| Put the spoon on the cloth | 12 / 24 | 50.00% |
| Put the eggplant in the basket | 22 / 24 | 91.67% |
| **All four tasks** | **46 / 96** | **47.92%** |

## Restore a released Qwen3-VL-OFT checkpoint

Each release contains a full StarVLA policy split into 16 parts. From the downloaded model directory, run `python merge_checkpoint.py` to reconstruct the `.pt` file. Keep `config.yaml`, `config.full.yaml` and `dataset_statistics.json` alongside the `checkpoints/` directory. The model cards describe evaluation with a Qwen3-VL MoE-capable policy server. [Qwen3-VL MoE reference implementation](https://github.com/JinhuiYE/llavavla0/tree/starVLA-MOE)

## Train Qwen4-OFT on LIBERO

The training recipe pairs Qwen4-35B-A3B with the StarVLA OFT action head. [Qwen4 backbone](../../../starVLA/model/modules/vlm/QWen4.py) · [OFT action prediction](../../../starVLA/model/framework/VLM4A/QwenOFT.py)

The `libero_all` mixture samples Spatial, Object, Goal and LIBERO-10 with equal weights. Each example contains a task instruction, the external and wrist camera views at one timestep, and eight consecutive 7-D control targets. Qwen4 encodes each observation independently. The action head reads the hidden states at eight `◆` tokens and predicts the controls with a mean absolute error loss.

Activate the StarVLA training environment and run the example from the repository root. Set `QWEN4_MODEL` to the local Hugging Face directory containing the weights, tokenizer and image processor. The Transformers build must support `qwen4_moe`. The base model and a Qwen4 StarRUA checkpoint exported to Hugging Face format can both initialize the backbone. StarVLA initializes the action head at the start of training.

Set `LIBERO_DATA_ROOT` to the directory containing the four LeRobot datasets. The recipe defaults to LeRobot v3.0. For v2 data from the LIBERO preparation script, append `--datasets.vla_data.lerobot_version v2.0` to the command. [Data preparation](../../simBenchmarks/LIBERO/data_preparation.sh) · [LIBERO setup and evaluation](../../simBenchmarks/LIBERO/README.md)

```bash
export QWEN4_MODEL=playground/Pretrained_models/Qwen4-35B-A3B
export LIBERO_DATA_ROOT=playground/Datasets/LEROBOT_LIBERO_DATA
bash examples/modelExtensions/starMoE/train_files/train_qwen4_oft_libero.sh
```

Accelerate reads `--config_file` to launch two GPU processes, shard model parameters with FSDP2 and offload shards and optimizer state to CPU. StarVLA reads `--config_yaml` to select the backbone, data mixture, per-GPU batch size and training schedule. [Training launcher](train_files/train_qwen4_oft_libero.sh) · [Accelerate configuration](train_files/qwen4_oft_fsdp2.yaml) · [StarVLA training recipe](train_files/qwen4_oft.yaml) · [Trainer](../../../starVLA/training/train_starvla.py)

The default run uses AdamW for eight updates, with one example per GPU and a global batch of two. The launcher forwards extra arguments to the trainer. For a longer run, append `--trainer.max_train_steps` followed by the intended number of updates. The trainer saves intermediate policy weights every 10,000 optimizer updates and writes the final policy to `playground/Checkpoints/qwen4_oft_libero/final_model/pytorch_model.pt`. The run directory also contains the action normalization statistics and resolved training configuration.

## Qwen4-OFT two-GPU validation

The default run with seed 42 processed 2 Spatial, 5 Object, 3 Goal and 6 LIBERO-10 examples. Both ranks recorded weight changes in the vision encoder, MoE router, routed and shared experts, and action head. After reloading the exported policy, one observation from each suite produced eight finite 7-D actions.

A separate capacity test fit two examples per GPU with gradient accumulation set to one. It recomputed the 39 text blocks without the N-gram table and all vision blocks, kept the inputs for recomputation on CPU, and skipped gathering the N-gram lookup weights during backward. All three updates changed the N-gram table, MoE and action head. The last two updates averaged 36.73 seconds each at global batch four (0.109 examples/s). This test used an experimental training hook and skipped the final policy export.
