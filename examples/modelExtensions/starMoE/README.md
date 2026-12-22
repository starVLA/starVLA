# starMoE

**starMoE** brings sparse Mixture-of-Experts (MoE) vision-language backbones into StarVLA.

Scaling VLA policies with dense VLMs runs into a sharp capacity–latency trade-off: compact models hit a ceiling on physical reasoning, while large dense models are expensive to train and slow for closed-loop control. Sparse MoE backbones decouple model capacity from active compute—bringing 30B-scale multimodal knowledge at ~3B active-parameter cost.

This extension pairs `Qwen3-VL-30B-A3B` and `Qwen4-35B-A3B` with StarVLA's `QwenOFT` framework, providing released checkpoints and end-to-end training recipes.

---

## Released Checkpoints

| Policy | Base VLM | Dataset | Result | Checkpoint |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B-OFT-LIBERO** | `Qwen/Qwen4-35B-A3B` | `libero_all` | **96.90%** | [🤗 Hugging Face](https://huggingface.co/shareRUA/qwen4-35b-a3b-oft-libero) |
| **Qwen3-VL-30B-A3B-OFT-LIBERO** | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `libero_all` | **95.70%** | [🤗 Hugging Face](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO) |
| **Qwen3-VL-30B-A3B-OFT-Bridge-RT1** | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `bridge_rt_1` | **47.92%** | [🤗 Hugging Face](https://huggingface.co/StarVLA/Qwen3-VL-30B-A3B-OFT-Bridge-RT1) |

### LIBERO

| Suite | Qwen3-VL-30B-A3B-OFT (50k) | **Qwen4-35B-A3B-OFT (4k)** |
| --- | ---: | ---: |
| LIBERO-Spatial | 95.40% (477 / 500) | **97.20%** (486 / 500) |
| LIBERO-Object | 99.00% (495 / 500) | **99.80%** (499 / 500) |
| LIBERO-Goal | 97.40% (487 / 500) | **98.60%** (493 / 500) |
| LIBERO-10 | 91.00% (455 / 500) | **92.00%** (460 / 500) |
| **Average** | **95.70%** (1,914 / 2,000) | **96.90%** (1,938 / 2,000) |

### SimplerEnv WidowX (`Qwen3-VL-30B-A3B-OFT-Bridge-RT1`, step 40k)

| Task | Success / Episodes | Success Rate |
| --- | ---: | ---: |
| Stack green cube on yellow cube | 1 / 24 | 4.17% |
| Put carrot on plate | 11 / 24 | 45.83% |
| Put spoon on cloth | 12 / 24 | 50.00% |
| Put eggplant in basket | 22 / 24 | 91.67% |
| **Average** | **46 / 96** | **47.92%** |

---

## Restore and Evaluate

Each checkpoint is distributed in sharded parts on Hugging Face (`16` parts for Qwen3-VL-MoE, `32` parts for Qwen4-MoE). Download and run `merge_checkpoint.py` before starting the policy server (keep `config.yaml`, `config.full.yaml`, and `dataset_statistics.json` alongside `checkpoints/`):

```bash
hf download StarVLA/Qwen3-VL-30B-A3B-OFT-LIBERO --local-dir ./Qwen3-VL-30B-A3B-OFT-LIBERO
cd Qwen3-VL-30B-A3B-OFT-LIBERO
python merge_checkpoint.py
```

### LIBERO Evaluation

```bash
# Terminal 1: policy server
export STARVLA_DIR="$PWD"
export CKPT=/path/to/Qwen3-VL-30B-A3B-OFT-LIBERO/checkpoints/steps_50000_pytorch_model.pt
export GPU_ID=0 PORT=6694
bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh

# Terminal 2: LIBERO rollout (libero_spatial / libero_object / libero_goal / libero_10)
export TASK_SUITE_NAME=libero_spatial NUM_TRIALS_PER_TASK=50
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh
```

### SimplerEnv Evaluation

```bash
export STARVLA_DIR="$PWD"
export your_ckpt=/path/to/Qwen3-VL-30B-A3B-OFT-Bridge-RT1/checkpoints/steps_40000_pytorch_model.pt
export gpu_id=0 port=6678
bash examples/simBenchmarks/SimplerEnv/eval_files/run_policy_server.sh
```

Then run the SimplerEnv client (`examples/simBenchmarks/SimplerEnv/eval_files/start_simpler_env.py`) on the same port. See the [LIBERO](../../simBenchmarks/LIBERO/README.md) and [SimplerEnv](../../simBenchmarks/SimplerEnv/README.md) guides for environment setup.

---

## Training

### Qwen3-VL-30B-A3B-OFT

```bash
export QWEN3_MOE_MODEL=playground/Pretrained_models/Qwen3-VL-30B-A3B-Instruct
export LIBERO_DATA_ROOT=playground/Datasets/LEROBOT_LIBERO_DATA
bash examples/modelExtensions/starMoE/train_files/train_qwen3_moe_oft_libero.sh
```

- Recipes: [`qwen3_moe_oft_libero.yaml`](train_files/qwen3_moe_oft_libero.yaml) · [`qwen3_moe_oft_bridge_rt1.yaml`](train_files/qwen3_moe_oft_bridge_rt1.yaml) · [`train_qwen3_moe_oft_libero.sh`](train_files/train_qwen3_moe_oft_libero.sh)
- Distributed config: [`deepspeed_zero2_offload_optimizer.yaml`](../../../starVLA/config/deepseeds/deepspeed_zero2_offload_optimizer.yaml)
- Backbone: [`QWen3.py`](../../../starVLA/model/modules/vlm/QWen3.py)

### Qwen4-35B-A3B-OFT

```bash
export QWEN4_MODEL=playground/Pretrained_models/Qwen4-35B-A3B
export LIBERO_DATA_ROOT=playground/Datasets/LEROBOT_LIBERO_DATA
bash examples/modelExtensions/starMoE/train_files/train_qwen4_oft_libero.sh
```

- Recipes: [`qwen4_oft.yaml`](train_files/qwen4_oft.yaml) · [`qwen4_oft_fsdp2.yaml`](train_files/qwen4_oft_fsdp2.yaml) · [`train_qwen4_oft_libero.sh`](train_files/train_qwen4_oft_libero.sh)
- Backbone: [`QWen4.py`](../../../starVLA/model/modules/vlm/QWen4.py)
- Append `--trainer.max_train_steps <N>` to set training steps, or `--datasets.vla_data.lerobot_version v2.0` for LeRobot v2 datasets.
