# Quick Start: Train & Evaluate Your First VLA with LIBERO

This guide walks you through the complete StarVLA workflow — from installation to training to evaluation — using the **LIBERO** benchmark as a concrete, end-to-end example. By the end you will have a trained VLA policy and know how to evaluate it in simulation.

> **Just want to evaluate a released checkpoint?** Jump to [Evaluate a Pretrained Checkpoint](#-evaluate-a-pretrained-checkpoint) — no training required.
>
> **Bringing your own dataset / robot?** Read [`integrate_your_dataset.md`](integrate_your_dataset.md)
> for the end-to-end "use my own data" guide, or activate the bundled
> [agent skill](agent_skills/integrate-starvla-dataset/README.md) to have a
> code agent (Claude Code, VS Code Copilot, …) drive the integration for you.

---

## Table of Contents

- [0. Installation](#0-installation)
- [1. Verify Your Installation](#1-verify-your-installation)
- [2. Prepare Training Data](#2-prepare-training-data)
- [3. Prepare Pretrained Models](#3-prepare-pretrained-models)
- [4. Understanding the Training Config](#4-understanding-the-training-config)
- [5. Understanding the Training Script](#5-understanding-the-training-script)
- [6. Launch Training](#6-launch-training)
- [7. Evaluate a Pretrained Checkpoint](#7-evaluate-a-pretrained-checkpoint)
- [Next Steps](#next-steps)

---

## 0. Installation

```bash
git clone https://github.com/starVLA/starVLA
cd starVLA

conda create -n starVLA python=3.10 -y
conda activate starVLA

pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .
```
<details>
<summary><b>⚠️ Common Issues</b></summary>

flash-attn can be tricky to install because it must match your system's CUDA toolkit (nvcc) and PyTorch versions. The `--no-build-isolation` flag resolves most issues, but on newer systems you may need to manually choose a compatible flash-attn version. Ensure your CUDA driver/toolkit and torch versions are aligned. Check your environment:

```bash
nvcc -V
pip list | grep -E 'torch|transformers|flash-attn'
```

If issues persist, pick a flash-attn release that matches your versions (CUDA and torch) or ask ChatGPT with its search function for help with the outputs above.

We have verified that `flash-attn==2.7.4.post1` works well with nvcc versions `12.0` and `12.4`.

</details>

---

## 1. Verify Your Installation

Run a quick smoke test to make sure the framework loads correctly:

```bash
python starVLA/model/framework/VLM4A/QwenGR00T.py
```

This requires [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) at `./playground/Pretrained_models/Qwen3-VL-4B-Instruct` (see [Step 3](#3-prepare-pretrained-models)). It should print the model architecture and run a forward pass on fake data without errors.

---

## 2. Prepare Training Data

StarVLA uses **LeRobot-format** datasets. We provide a one-command script to download all four LIBERO suites (Spatial, Object, Goal, Long-Horizon) plus the co-training VLM data:

```bash
# Set DEST to where you want to store the raw data (can be a shared disk)
export DEST=/path/to/your/data/directory
bash examples/simBenchmarks/LIBERO/data_preparation.sh
```

This script will:
1. Download 4 LIBERO subsets from HuggingFace (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`)
2. Download the VLM co-training data ([LLaVA-OneVision-COCO](https://huggingface.co/datasets/StarVLA/LLaVA-OneVision-COCO))
3. Create symlinks under `playground/Datasets/`
4. Copy `modality.json` into each dataset's `meta/` folder

<details>
<summary><b>Manual download (alternative)</b></summary>

```bash
# Download each dataset individually
huggingface-cli download IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot --repo-type dataset --local-dir playground/Datasets/LEROBOT_LIBERO_DATA/libero_spatial_no_noops_1.0.0_lerobot
huggingface-cli download IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot  --repo-type dataset --local-dir playground/Datasets/LEROBOT_LIBERO_DATA/libero_object_no_noops_1.0.0_lerobot
huggingface-cli download IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot    --repo-type dataset --local-dir playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot
huggingface-cli download IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot      --repo-type dataset --local-dir playground/Datasets/LEROBOT_LIBERO_DATA/libero_10_no_noops_1.0.0_lerobot

# Copy modality.json to each subset
for d in playground/Datasets/LEROBOT_LIBERO_DATA/*/; do
  cp examples/simBenchmarks/LIBERO/train_files/modality.json "$d/meta/"
done
```
</details>

After this step, your `playground/Datasets/` should look like:

```
playground/Datasets/
├── LEROBOT_LIBERO_DATA/
│   ├── libero_spatial_no_noops_1.0.0_lerobot/
│   │   ├── meta/
│   │   │   ├── modality.json        ← required
│   │   │   └── ...
│   │   └── ...
│   ├── libero_object_no_noops_1.0.0_lerobot/
│   ├── libero_goal_no_noops_1.0.0_lerobot/
│   └── libero_10_no_noops_1.0.0_lerobot/
└── LLaVA-OneVision-COCO/             ← VLM co-training data
```

### Verify Your Dataloader

To make sure the data can be loaded correctly:

```bash
python starVLA/dataloader/lerobot_datasets.py \
  --config_yaml examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml
```

---

## 3. Prepare Pretrained Models

Download the base VLM to `playground/Pretrained_models/`:

```bash
# Qwen3-VL (recommended)
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir playground/Pretrained_models/Qwen3-VL-4B-Instruct

# VLAct continued-pretrained Qwen3-VL backbone (optional)
huggingface-cli download StarVLA/VLAct_Qwen3_Pretrain --local-dir playground/Pretrained_models/VLAct_Qwen3_Pretrain

# For FAST framework, use the action-extended version instead:
# huggingface-cli download StarVLA/Qwen3-VL-4B-Instruct-Action --local-dir playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action
```

To fine-tune from VLAct, set `framework.qwenvl.base_vlm` to the downloaded VLAct directory (or to
`StarVLA/VLAct_Qwen3_Pretrain` for direct Hugging Face loading). VLAct is compatible with fresh OFT,
PI, and GR00T action heads. See the [VLAct paper and citation](../README.md#citation).

See [Model Zoo](model_zoo.md) for all available base models and finetuned checkpoints.

---

## 4. Understanding the Training Config

The config YAML at [`examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml`](../examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml) defines the entire training setup. Here are the key sections:

### Framework

```yaml
framework:
  name: QwenGR00T                # which VLA architecture to use
  qwenvl:
    base_vlm: ./playground/Pretrained_models/Qwen3-VL-4B-Instruct
    attn_implementation: flash_attention_2
  action_model:
    action_dim: 7                # LIBERO: 7-DoF (xyz + rpy + gripper)
    state_dim: 7
    future_action_window_size: 7 # predict 7 future steps
    action_horizon: 8            # total action chunk size
```

StarVLA supports four framework variants — just change `framework.name`:

| Framework | Name | Description |
|-----------|------|-------------|
| StarVLA-OFT | `QwenOFT` | MLP action head, simple & fast |
| StarVLA-FAST | `QwenFAST` | Discrete action tokens, autoregressive |
| StarVLA-π | `QwenPI_v3` | Flow-matching diffusion action head |
| StarVLA-GR00T | `QwenGR00T` | Dual-system: VLM (System 2) + Flow-matching (System 1) |

### Datasets

```yaml
datasets:
  vlm_data:                       # VLM co-training data (improves generalization)
    dataset_py: vlm_datasets
    per_device_batch_size: 4

  vla_data:                       # Robot action data
    dataset_py: lerobot_datasets
    data_root_dir: playground/Datasets/LEROBOT_LIBERO_DATA
    data_mix: libero_all          # all 4 suites; use "libero_goal" for single suite
    per_device_batch_size: 16
```

The `data_mix` field selects which datasets to combine. These mixtures are defined in [`examples/simBenchmarks/LIBERO/train_files/data_registry/data_config.py`](../examples/simBenchmarks/LIBERO/train_files/data_registry/data_config.py):

```python
DATASET_NAMED_MIXTURES = {
    "libero_all": [                              # all 4 suites
        ("libero_object_no_noops_1.0.0_lerobot",  1.0, "libero_franka"),
        ("libero_goal_no_noops_1.0.0_lerobot",    1.0, "libero_franka"),
        ("libero_spatial_no_noops_1.0.0_lerobot",  1.0, "libero_franka"),
        ("libero_10_no_noops_1.0.0_lerobot",      1.0, "libero_franka"),
    ],
    "libero_goal": [                             # single suite
        ("libero_goal_no_noops_1.0.0_lerobot",    1.0, "libero_franka"),
    ],
}
```


### Trainer

```yaml
trainer:
  max_train_steps: 100000
  save_interval: 10000            # save checkpoint every N steps
  eval_interval: 100             # log eval metrics every N steps
  learning_rate:
    base: 2.5e-05                # default LR
    qwen_vl_interface: 1.0e-05   # lower LR for VLM layers
    action_model: 1.0e-04        # higher LR for action head
  loss_scale:
    vla: 1.0                     # action loss weight
    vlm: 0.1                     # VLM co-training loss weight
```

---

## 5. Understanding the Training Script

The training script [`examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh`](../examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh) wraps around `accelerate launch`. Key variables to customize:

```bash
###########################################################################################
# === Modify these for your environment ===
Framework_name=QwenOFT              # QwenOFT | QwenFAST | QwenPI_v3 | QwenGR00T
freeze_module_list=''               # e.g. 'qwen_vl' to freeze VLM backbone
base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct
config_yaml=./examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml
libero_data_root=playground/Datasets/LEROBOT_LIBERO_DATA
data_mix=libero_all                 # or libero_goal for single suite
run_root_dir=./results/Checkpoints
run_id=my_first_libero_run          # unique experiment name
###########################################################################################
```

The script launches distributed training with DeepSpeed ZeRO-2:

```bash
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \                    # number of GPUs
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  ...
```

> **Note:** Command-line arguments override YAML config values. This lets you keep one base config and vary parameters per experiment.

---

## 6. Launch Training

```bash
# From the repository root
bash examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh
```

### What to expect

- Checkpoints are saved to `results/Checkpoints/{run_id}/checkpoints/`
- Training logs go to W&B (set `WANDB_MODE=disabled` to skip)
- The script copies itself to the output directory for reproducibility
- With 8× A100/H800 GPUs, training on `libero_all` takes roughly 30K steps (~10 epochs)

### Adjusting GPU count

Edit `--num_processes` in the script and `num_processes` in `starVLA/config/deepseeds/deepspeed_zero2.yaml` to match your available GPUs.

---

## 7. Evaluate a Pretrained Checkpoint

By default, LIBERO evaluation runs through [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit>=0.12.1`), which builds the pinned LIBERO simulator environment and runs evaluation in one command.

### Step 0: Install RoboScope Kit and build the LIBERO runtime

`roboscope-kit` requires **Python 3.11+** (Linux x86_64 with `conda` or `micromamba`). Because Section 0 above creates a Python 3.10 `starVLA` environment, install `roboscope-kit` in a separate Python 3.12 environment and build the pinned LIBERO runtime into `./libero` from the StarVLA repository root:

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install roboscope-kit
roboscope build libero ./libero
```

- `roboscope build libero ./libero` creates `./libero` (pinned LIBERO checkout, Python 3.10 simulator env, `benchmark-manifest.json`), writes a `*` `.gitignore` inside `./libero` so `git status` stays clean, and registers the path for `roboscope eval`. Omit `./libero` to install into the shared `~/.roboscope/benchmarks/libero` directory instead.
- `roboscope eval` automatically injects `roboscope_kit` onto `--policy`'s `PYTHONPATH`, so you do **not** need to install `roboscope-kit` inside your Python 3.10 `starVLA` environment — only `msgpack` is needed there (already pulled in by `deepspeed` in `requirements.txt`; run `pip install msgpack` inside `starVLA` if missing).
- If your `starVLA` environment already uses Python 3.11+, you can run `pip install roboscope-kit` and `roboscope build libero ./libero` directly inside `starVLA` and omit `/path/to/starVLA/bin/python` / `STARVLA_PYTHON` in Step 2.

### Step 1: Download a checkpoint

Download a pretrained checkpoint from [🤗 StarVLA/bench-libero](https://huggingface.co/collections/StarVLA/bench-libero):

```bash
huggingface-cli download StarVLA/Qwen3-VL-OFT-LIBERO-4in1 \
  --local-dir playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1
```

### Step 2: Run evaluation

From the StarVLA repository root (default `K1/G1`, autotune off):

```bash
roboscope eval libero libero_goal \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py"
```

Omit `libero_goal` to evaluate all four standard suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`). You can also use the helper script (auto-detects `./libero` and falls back to `~/.roboscope`):

```bash
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
TASK_SUITE_NAME=libero_goal \
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_roboscope.sh
```

### What to expect

- Each task runs 50 episodes by default. For a shorter run, pass `--episodes N`, or replace `--concurrency 1 --replicas 1` with `--quick-test` (with `eval_libero_roboscope.sh`, passing `--quick-test` drops `--concurrency 1 --replicas 1` automatically).
- Default evaluation runs at `--concurrency 1 --replicas 1` (`K1/G1`) without autotuning. Omit `--concurrency 1 --replicas 1` (or set `AUTOTUNE=1` with `eval_libero_roboscope.sh`, optionally adding `--cuda-mps`) to automatically tune parallel workers and policy replicas.
- Per-episode results, summary JSON, and logs are saved under `./roboscope-runs/` (automatically git-ignored with a `*` `.gitignore` by `roboscope-kit>=0.12.1`, or pass `--output-dir <dir>` to write elsewhere).

> **Tip:** To evaluate your own trained checkpoint, point `--checkpoint` (or `CKPT`) to `results/Checkpoints/{run_id}/checkpoints/steps_XXXXX_pytorch_model.pt`. The original two-terminal WebSocket scripts (`run_policy_server.sh` + `eval_libero.sh`) remain untouched — see [`examples/simBenchmarks/LIBERO/README.md`](../examples/simBenchmarks/LIBERO/README.md).

---

## Next Steps

- **Try a different framework:** Change `Framework_name` in the training script to `QwenGR00T`, `QwenPI_v3`, or `QwenFAST`
- **Explore other benchmarks:** Check out [SimplerEnv](../examples/simBenchmarks/SimplerEnv/), [RoboTwin](../examples/simBenchmarks/Robotwin/), [Calvin](../examples/simBenchmarks/calvin/), or [Behavior-1K](../examples/simBenchmarks/Behavior/)
- **World-Model-for-Action:** Use video-generation models (Cosmos, Wan) as action backbones — see [WM4A](WM4A.md)
- **Co-train with VLM data:** Learn how multi-objective training works in [CoTrainVLM](../examples/modelExtensions/CoTrainVLM/)
- **Deploy on real robots:** See the [Franka example](../examples/realRobots/Franka/) for real-world deployment
- **RL post-training:** Check [StarVLA × RLinf](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/starvla.html)
