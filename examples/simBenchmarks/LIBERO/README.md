# 🚀 LIBERO Evaluation

This document provides instructions for reproducing our **experimental results** with LIBERO.
By default, LIBERO evaluation uses [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit>=0.12.1`). It installs the pinned LIBERO runtime in one command and evaluates StarVLA checkpoints under the same LIBERO protocol and preprocessing as the legacy WebSocket path.

The evaluation workflow consists of two steps:

1. Install `roboscope-kit` and build the LIBERO runtime into `./libero` once (`roboscope build libero ./libero`).
2. Run evaluation with a single command (`roboscope eval libero ...` or `eval_libero_roboscope.sh`), defaulting to `K1/G1` (`--concurrency 1 --replicas 1`, autotune off).

Verified on **NVIDIA RTX 4090** GPUs (Linux x86_64 with `conda` or `micromamba`).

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

`roboscope-kit` requires **Python 3.11+** (Linux x86_64 with `conda` or `micromamba`). Because StarVLA's default environment uses Python 3.10, install `roboscope-kit` in a lightweight Python 3.12 environment and build the LIBERO runtime into `./libero` from the StarVLA repository root:

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install roboscope-kit
roboscope build libero ./libero
```

- **Split-environment execution:** `roboscope eval` automatically injects `roboscope_kit` onto `--policy`'s `PYTHONPATH`, so your Python 3.10 `starVLA` environment does **not** need `roboscope-kit` installed — only `msgpack` (already pulled in by `deepspeed` in `requirements.txt`; run `pip install msgpack` inside `starVLA` if missing).
- **Single-environment option (Python 3.11+):** If your `starVLA` environment already uses Python 3.11+, run `pip install roboscope-kit` and `roboscope build libero ./libero` directly inside `starVLA`, and omit `/path/to/starVLA/bin/python` / `STARVLA_PYTHON` in the commands below.
- **Runtime directory & Git cleanliness:** `roboscope build libero ./libero` builds the pinned LIBERO checkout, Python 3.10 simulator environment, and `benchmark-manifest.json` into `./libero`, writes a `*` `.gitignore` inside `./libero` so `git status` stays clean, and registers it for `roboscope eval`. Omit `./libero` (`roboscope build libero`) to share one runtime under `~/.roboscope/benchmarks/libero`, or re-run the same command to resume an interrupted build.

---

## 🚀 2. Evaluation Workflow

Run the evaluation **from the StarVLA repository root** (omit `/path/to/starVLA/bin/python` or `STARVLA_PYTHON` if `roboscope-kit` is installed inside the same Python 3.11+ `starVLA` environment).

### Default: Single-command evaluation with RoboScope Kit

Evaluate all four standard LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) at the default `K1/G1` setting (autotune off):

```bash
roboscope eval libero \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py"
```

Common options:
- **Specific suites, tasks, or episode count:** append suite names after `libero` (e.g., `roboscope eval libero libero_goal`) and/or pass `--tasks 0,1 --episodes 10`.
- **Quick smoke test:** replace `--concurrency 1 --replicas 1` with `--quick-test` (`--quick-test` fixes `K1/G1` and cannot be combined with `--concurrency`/`--replicas`).
- **Config overrides:** pass repeatable `--config-override KEY=VALUE` inside `--policy` to override the checkpoint config, for example `--config-override framework.qwenvl.base_vlm=/path/to/Qwen3-VL-4B-Instruct` when the base VLM is not under the repository root.
- **Higher throughput / autotune:** omit `--concurrency 1 --replicas 1` to let RoboScope Kit autotune workers and replicas, or set explicit `--concurrency K --replicas G` (optionally with `--cuda-mps`).

### Wrapper entrypoint: `eval_libero_roboscope.sh`

`eval_libero_roboscope.sh` wraps `roboscope eval libero` at default `K1/G1`, auto-detects `./libero` (falling back to `~/.roboscope`), forwards extra flags (including `--quick-test`, `--concurrency`, `--replicas`, `--cuda-mps`), and leaves `eval_libero.sh` untouched:

```bash
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=playground/Pretrained_models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt \
TASK_SUITE_NAME=libero_goal \
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero_roboscope.sh
```

Environment variables: `CKPT` (required), `STARVLA_PYTHON`, `TASK_SUITE_NAME`, `NUM_TRIALS_PER_TASK`, `UNNORM_KEY`, `CONFIG_OVERRIDE` (space-separated `KEY=VALUE` config overrides), `USE_BF16=0`, `USE_CANONICAL_FORWARD`, `RUNTIME`, `OUTPUT_DIR`, `AUTOTUNE=1`.

Results, per-episode outcomes, and logs are written under `./roboscope-runs/<benchmark>-<suite>-<timestamp>/` (automatically git-ignored with a `*` `.gitignore` by `roboscope-kit>=0.12.1`, or pass `--output-dir` / `OUTPUT_DIR`). RoboScope Kit disables per-episode replay video encoding by default for speed.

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

Or directly via `roboscope eval`:

```bash
roboscope eval libero \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/LIBERO/eval_files/roboscope_libero_policy.py --config-override framework.action_model.diffusion_model_cfg.use_canonical_forward=false"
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
