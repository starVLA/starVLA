# 🚀 LIBERO Evaluation

This document provides instructions for reproducing our **experimental results** with LIBERO.
By default, LIBERO evaluation uses [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit`), which builds the pinned LIBERO simulator environment in one command, launches the StarVLA policy automatically, and scores episodes under the exact same LIBERO protocol and StarVLA preprocessing as the legacy WebSocket path. Default commands run at `K1/G1` (`--concurrency 1 --replicas 1`, autotune off) for deterministic single-worker evaluation, with optional autotune or multi-worker/MPS scaling when you want faster throughput.

The evaluation process consists of two steps:

1. Install `roboscope-kit` and build the LIBERO simulator runtime into `./libero` once (`roboscope build libero ./libero`).
2. Run evaluation with a single command (`roboscope eval libero ...` or `bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_roboscope.sh`).

We have verified the RoboScope Kit workflow on **NVIDIA RTX 4090** GPUs (Linux x86_64 with `conda` or `micromamba`).

> 💡 **AMD GPU Support:** Community members have verified that starVLA also works on **AMD Instinct MI300X** GPUs with ROCm 6.4 — with zero source code changes. The only modification needed is setting `--framework.qwenvl.attn_implementation sdpa`. For a detailed setup guide and benchmark results, see [Issue #254](https://github.com/starVLA/starVLA/issues/254).

---


## ⬇️ 0. Download Checkpoints


We provide a collection of pretrained checkpoints on Hugging Face to make community evaluation easier: [🤗 StarVLA/bench-libero](https://huggingface.co/collections/StarVLA/bench-libero). Their corresponding results on LIBERO are summarized in the table below.

### 📊 Experimental Results

| Model               | Steps | Epochs | Spatial | Object | Goal | Long  | Avg   |
|---------------------|-------|--------|---------|--------|------|-------|-------|
| $\pi_0$+FAST | -     | -      | 96.4    | 96.8   | 88.6 | 60.2  | 85.5  |
| OpenVLA-OFT | 175K  | 223    | 97.6    | 98.4   | 97.9 | 94.5  | 97.1  |
| $\pi_0$             | -     | -      | 96.8    | 98.8   | 95.8 | 85.2  | 94.1  |
| GR00T-N1.5 | 20K   | 203    | 92.0    | 92.0   | 86.0 | 76.0  | 86.5  |
| **VLAct** | - | - | 94.6 | 100.0 | 97.6 | 94.8 | 96.7 |
| **StarVLA-FAST (Qwen2.5-VL)** | 30K   | 9.54   | 97.3    | 97.2   | 96.1 | 90.2  | 95.2  |
| **StarVLA-OFT (Qwen2.5-VL)**  | 30K   | 9.54   | 97.4    | 98.0   | 96.8 | 92.0  | 96.1  |
| **StarVLA-π (Qwen2.5-VL)**    | 30K   | 9.54   | 98.2    | 99.2   | 95.6 | 88.4  | 95.4  |
| **StarVLA-GR00T (Qwen2.5-VL)**| 30K   | 9.54   | 97.8    | 98.2   | 94.6 | 90.8  | 95.4  |
| **StarVLA-FAST (Qwen3-VL)**   | 30K   | 9.54   | 97.3    | 97.4   | 96.3 | 90.6  | 95.4  |
| **StarVLA-OFT (Qwen3-VL)**    | 30K   | 9.54   | 97.8    | 98.6   | 96.2 | 93.8  | 96.6  |
| **StarVLA-π (Qwen3-VL)**      | 30K   | 9.54   | 98.8    | 99.6   | 95.8 | 88.4  | 95.7  |
| **StarVLA-GR00T (Qwen3-VL)**  | 30K   | 9.54   | 97.8    | 98.8   | 97.4 | 92.0  | 96.5  |

We train one policy for all 4 suites. All
scores are averaged over 500 trials for each task suite (10 tasks × 50 episodes).

---


## 📦 1. Environment Setup

`roboscope-kit` requires **Python 3.11+**. From the StarVLA repository root, if your `starVLA` environment already uses Python 3.11+, install `roboscope-kit` directly into it and build the LIBERO runtime into `./libero`:

```bash
pip install roboscope-kit
roboscope build libero ./libero
```

If your `starVLA` environment uses Python 3.10, install `roboscope-kit` in a lightweight Python 3.12 environment (the `roboscope` CLI will launch the Policy with your `starVLA` Python; make sure `msgpack` is installed in your `starVLA` environment via `pip install msgpack` if not already present):

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install roboscope-kit
roboscope build libero ./libero
```

`roboscope build libero ./libero` requires Linux x86_64 and `conda`/`micromamba`. It creates a local `./libero` directory (with the pinned LIBERO checkout, Python 3.10 simulator environment, and `benchmark-manifest.json`) and registers it for `roboscope eval`. To share one runtime across checkouts, omit `./libero` (`roboscope build libero`, which installs into `~/.roboscope/benchmarks/libero`) or pass any custom path. If a download or build step is interrupted, re-run the same `roboscope build libero ./libero` command to continue from completed steps.

---

## 🚀 2. Evaluation Workflow

Run the evaluation **from the StarVLA repository root**.

### Default: Single-command evaluation with RoboScope Kit

Evaluate all four standard LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) at the default `K1/G1` setting (autotune off):

```bash
roboscope eval libero \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --policy examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py
```

Evaluate one or more specific suites (or pass `--episodes N`, `--tasks 0,1`, `--quick-test`):

```bash
roboscope eval libero libero_goal \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --policy examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py
```

If `roboscope` runs in a separate environment from `starVLA`, specify the `starVLA` Python interpreter inside `--policy`:

```bash
roboscope eval libero libero_goal \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py"
```

You can also use the wrapper script `eval_libero_roboscope.sh`, which auto-detects `./libero` (falling back to `~/.roboscope`), defaults to `--concurrency 1 --replicas 1`, and leaves `eval_libero.sh` untouched (omit `STARVLA_PYTHON` if `roboscope-kit` is installed inside the same Python 3.11+ `starVLA` environment; set `AUTOTUNE=1` or pass `--concurrency K --replicas G --cuda-mps` for parallel evaluation):

```bash
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
TASK_SUITE_NAME=libero_goal \
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_roboscope.sh
```

To enable RoboScope Kit's automatic concurrency/replica tuning for faster evaluation on high-VRAM GPUs, omit `--concurrency 1 --replicas 1` (or set `AUTOTUNE=1` with `eval_libero_roboscope.sh`, optionally adding `--cuda-mps`).

Results, per-episode outcomes, and logs are written under `./roboscope-runs/<benchmark>-<suite>-<timestamp>/` (or `--output-dir`). RoboScope Kit disables per-episode replay video encoding by default for speed.

### Released Qwen3-PI LIBERO checkpoint compatibility

PR #373 introduced the canonical LayerwiseFM path used by current and newly
trained models. The released `StarVLA/Qwen3-VL-PI-LIBERO-4in1` checkpoint was
trained with historical LayerwiseFM semantics, so evaluate that checkpoint with
the compatibility override below:

```bash
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=/path/to/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \
USE_CANONICAL_FORWARD=false \
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_roboscope.sh
```

Or directly via `roboscope eval` (prefix `--policy` with `/path/to/starVLA/bin/python ` when `roboscope` runs in a separate environment):

```bash
roboscope eval libero \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \
  --policy "examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py --config-override framework.action_model.diffusion_model_cfg.use_canonical_forward=false"
```

When `USE_CANONICAL_FORWARD` is unset, the policy keeps the canonical default.
Do not edit the checkpoint `config.yaml`; use the override instead.
The released checkpoint config uses 4 inference steps.

<details>
<summary><b>WebSocket evaluation (original two-terminal workflow)</b></summary>

The original two-terminal WebSocket scripts (`run_policy_server.sh`, `eval_libero.sh`, `install_libero.sh`) remain untouched if you prefer a manual LIBERO checkout:

1. Follow the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) to install the base `LIBERO` environment (Python 3.10 recommended), then install:
   ```bash
   pip install tyro matplotlib mediapy websockets msgpack
   pip install numpy==1.24.4 mujoco==3.2.3
   ```
2. Terminal 1 (`starVLA` environment, from repo root):
   ```bash
   STARVLA_DIR="$PWD" \
   CKPT=/path/to/checkpoints/steps_50000_pytorch_model.pt \
   bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh
   ```
3. Terminal 2 (`LIBERO` environment, from repo root):
   ```bash
   STARVLA_DIR="$PWD" \
   LIBERO_HOME=/path/to/LIBERO \
   CKPT=/path/to/checkpoints/steps_50000_pytorch_model.pt \
   TASK_SUITE_NAME=libero_goal \
   bash examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh
   ```

</details>

![Example](example.gif)

---


# 🚀 LIBERO Training

## 📦 Step 0: Download the training dataset
Download the datasets to the playground/Datasets/LEROBOT_LIBERO_DATA directory:
- [LIBERO-spatial](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot)
- [LIBERO-object](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot)
- [LIBERO-goal](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot)
- [LIBERO-10](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot)

And move `modality.json` to each `$LEROBOT_LIBERO_DATA/subset/meta/modality.json`.

You could quickly prepare these by running:
```bash
# Set DEST to the directory where you want to store the data
export DEST=/path/to/your/data/directory
bash examples/simBenchmarks/LIBERO/data_preparation.sh
```


## 🚀 Step1: Start Training

Most of the required training files have been organized in [train_files](train_files).  

Please run the following command to start training:

```bash
bash examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh
```
⚠️ **Note:** Please ensure that you specify the correct path in `examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh`
