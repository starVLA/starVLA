# 🚀 Calvin Training and Evaluation

This document describes how to **train and evaluate StarVLA models on the Calvin benchmark**, including dataset preparation, training configuration, and evaluation procedures.
By default, evaluation uses [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit>=0.12.0`): it builds the pinned CALVIN simulator in one command and runs the official 1,000-sequence CALVIN challenge with the same preprocessing and gripper handling as the WebSocket client, without downloading the CALVIN dataset.

> **Note:** Calvin benchmark experiments were conducted by the UNT team. For inquiries, please contact Zhijie Song (1600013008@pku.edu.cn) or Feng Yan (bphengyan@163.com).


---

## 📊 Benchmark Results (Calvin)

| Model                                     | Avg. Length | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
| ----------------------------------------- | ----------- | ------ | ------ | ------ | ------ | ------ |
| **PI0***                                  | 2.954       | 84.8%  | 70.4%  | 55.9%  | 46.6%  | 37.7%  |
| **PI0.5***                                | 3.885       | 92.5%  | 84.0%  | 76.6%  | 71.0%  | 64.4%  |
| qwenpi (qwen2.5-vl-3B-instruct-action)    | 3.576       | 90.9%  | 79.5%  | 69.6%  | 62.2%  | 55.4%  |
| qwenpi (qwen3-vl-4B-instruct)             | 3.472       | 87.7%  | 75.2%  | 67.4%  | 61.8%  | 55.1%  |
| qwengr00t (qwen2.5-vl-3B-instruct)        | 3.697       | 91.7%  | 81.9%  | 72.7%  | 65.3%  | 58.1%  |
| qwengr00t (qwen2.5-vl-3B-instruct-action) | 3.786       | 92.5%  | 83.9%  | 74.4%  | 67.9%  | 59.9%  |
| qwengr00t (qwen3-vl-4B-instruct)          | 3.645       | 89.8%  | 79.9%  | 71.8%  | 64.9%  | 58.1%  |
| qwengr00t (qwen3-vl-4B-instruct-action)   | 3.757       | 91.1%  | 81.8%  | 74.1%  | 67.6%  | 61.1%  |


* **Models marked with `*` are trained by us.**
Other experimental results will be released soon.

---

## 📦 0. Dataset Preparation

### Training Dataset (LeRobot Format)

For training, the Calvin dataset must be converted into **LeRobot format**.

1. Convert the original Calvin dataset to LeRobot format.
   Please refer to **RoboTron-Mani (ICCV 2025)** for detailed instructions:
   👉 [https://github.com/EmbodiedAI-RoboTron/RoboTron-Mani/tree/lerobot/examples/calvin](https://github.com/EmbodiedAI-RoboTron/RoboTron-Mani/tree/lerobot/examples/simBenchmarks/calvin)

2. Copy the modality definition file:

   ```bash
   cp examples/simBenchmarks/calvin/train_files/modality.json <lerobot_dataset_path>/meta/modality.json
   ```

---

### Evaluation Dataset (Original Calvin Format)

> RoboScope Kit evaluation (Section 3) needs **no** CALVIN dataset: the official evaluator hard-codes the initial states, and `roboscope build calvin` assembles the environment D validation configuration from the pinned CALVIN sources. The dataset below is only needed for the WebSocket workflow.

For evaluation, use the **original Calvin dataset format**.

* The dataset path should directly contain the `validation/` directory.

⚠️ **Important Note**

Training and evaluation use **different dataset formats**:

* **Training**: LeRobot format (converted from original Calvin)
* **Evaluation**: Original Calvin format (with `validation/` folder)

---

## ⚙️ 1. Configure Data Mix

Configure the Calvin data mix in:

```
starVLA/dataloader/gr00t_lerobot/mixtures.py
```

Example configuration:

```python
"calvin_task_D_D": [
    ("task_D_D", 1.0, "libero_franka"),
],
```

Make sure the key name (e.g. `calvin_task_D_D`) matches the one used during training.

---

## 🚀 2. Training

⚠️ **Before training**, please double-check the following paths in
`examples/simBenchmarks/calvin/train_files/run_calvin_train.sh`:

* `calvin_data_root`: Path to the **LeRobot-format Calvin dataset**
* `data_mix`: Must match the key defined in `mixtures.py`

Start training with:

```bash
bash examples/simBenchmarks/calvin/train_files/run_calvin_train.sh
```

---

## 🧪 3. Evaluation

### Environment setup

`roboscope-kit` requires **Python 3.11+** (Linux x86_64 with `uv`) in every process that imports it, including the `starVLA` process that serves the Policy. Install the `roboscope` CLI in a lightweight Python 3.12 environment and build the CALVIN runtime into `./calvin` from the StarVLA repository root:

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install roboscope-kit
roboscope build calvin ./calvin
```

- **Split-environment execution:** `roboscope eval` automatically injects `roboscope_kit` onto `--policy`'s `PYTHONPATH`, so your `starVLA` environment does **not** need `roboscope-kit` installed — only `msgpack` (already pulled in by `deepspeed` in `requirements.txt`; run `pip install msgpack` inside `starVLA` if missing). That environment must still be **Python 3.11+**, because the Policy imports `roboscope_kit` and RoboScope Kit does not support Python 3.10, even through `PYTHONPATH`. If your `starVLA` environment uses Python 3.10, create the one you evaluate with using `python=3.11` and the same `requirements.txt`.
- **Single-environment option (Python 3.11+):** If your `starVLA` environment already uses Python 3.11+, run `pip install roboscope-kit` and `roboscope build calvin ./calvin` directly inside `starVLA`, and omit `/path/to/starVLA/bin/python` / `STARVLA_PYTHON` in the commands below.
- **Runtime directory & Git cleanliness:** `roboscope build calvin ./calvin` checks out the pinned `mees/calvin` and `calvin_env` sources, builds the CALVIN Python environment, downloads and verifies the official 1,000 evaluation sequences, writes `benchmark-manifest.json`, and writes a `*` `.gitignore` inside `./calvin` so `git status` stays clean. Omit `./calvin` to share one runtime under `~/.roboscope/benchmarks/calvin`.

> **Protocol notes:** Every suite (`task_D_D`, `task_ABC_D`, `task_ABCD_D`) evaluates on the official environment D challenge: the fixed, ordered list of 1,000 five-subtask sequences generated by CALVIN's `get_sequences(1000)`, pinned by SHA-256 and identical entry by entry to [`eval_files/eval_sequences.json`](eval_files/eval_sequences.json), with CALVIN's 360-step limit per subtask. The suite name only records the training split. The initial scenes are CALVIN's hand-defined initial conditions, not states taken from training episodes.

### Default: single-command evaluation with RoboScope Kit

Run from the StarVLA repository root (default `K1/G1`, autotune off):

```bash
roboscope eval calvin task_D_D \
  --runtime ./calvin \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/checkpoints/steps_30000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/calvin/eval_files/roboscope_calvin_policy.py"
```

Common options:
- **Fewer sequences:** `--episodes N` evaluates the first `N` of the 1,000 sequences (`--tasks` does not apply, because every sequence chains five subtasks).
- **Quick smoke test:** replace `--concurrency 1 --replicas 1` with `--quick-test`.
- **Higher throughput:** pass `--concurrency K --replicas G` (optionally with `--cuda-mps`), or omit both to let RoboScope Kit autotune them.
- **Un-normalization key:** the policy auto-selects the checkpoint's only `dataset_statistics.json` key; pass `--unnorm-key franka` inside `--policy` for multi-dataset checkpoints.
- **Checkpoints whose `config.yaml` names `data_mix: calvin_task_D_D`:** the CALVIN mixture is now registered as `calvin_task_D_D_v3.0` (the same `libero_franka` data config), and `PolicyServerWrapper` reads `data_mix` from the checkpoint's `config.yaml` when it builds the normalizer, so both this workflow and `server_policy.py` stop with `data_mix='calvin_task_D_D' not in DATASET_NAMED_MIXTURES`. Change that value to `calvin_task_D_D_v3.0` in (a copy of) the checkpoint directory.

Results (average length and `task_1`–`task_5` success rates), per-sequence records, and logs are written under `./roboscope-runs/calvin-<suite>-<timestamp>/` (pass `--output-dir results/<run_name>` to store them inside the git-ignored `results/` directory).

### Wrapper entrypoint: `eval_calvin_roboscope.sh`

`eval_calvin_roboscope.sh` wraps `roboscope eval calvin` at default `K1/G1`, auto-detects `./calvin` (falling back to `~/.roboscope`), forwards extra flags, and leaves `run_policy_server.sh` / `eval_calvin.sh` untouched:

```bash
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=/path/to/checkpoints/steps_30000_pytorch_model.pt \
bash examples/simBenchmarks/calvin/eval_files/eval_calvin_roboscope.sh
```

Environment variables: `CKPT` (required), `STARVLA_PYTHON`, `CALVIN_SUITE` (default `task_D_D`), `NUM_SEQUENCES`, `UNNORM_KEY`, `CONFIG_OVERRIDE` (space-separated `KEY=VALUE` config overrides), `USE_BF16=0`, `RUNTIME`, `OUTPUT_DIR`, `AUTOTUNE=1`.

<details>
<summary><b>WebSocket evaluation (original two-terminal workflow)</b></summary>

Evaluation requires **two terminals**, both launched from the **repository root**, but using **different conda environments**.

---

### Step 1. Launch Policy Server (StarVLA Environment)

In the first terminal, activate the `starVLA` conda environment and start the inference server:

```bash
bash examples/simBenchmarks/calvin/eval_files/run_policy_server.sh
```

⚠️ **Note:**
Ensure the checkpoint path specified in `run_policy_server.sh` is correct.

---

### Step 2. Run Calvin Evaluation (Calvin Environment)

In the second terminal, activate the `Calvin` conda environment and run:

```bash
bash examples/simBenchmarks/calvin/eval_files/eval_calvin.sh
```

⚠️ **Note:**
Please verify the following paths in `eval_calvin.sh`:

* `dataset_path`: Path to the **original Calvin dataset** (containing `validation/`)
* `your_ckpt`: Checkpoint path (must match the one used by the policy server)

⚠️ **Note:**
Additionally, you need to modify the following paths in `eval_calvin.py`:

* `dataset_path`: Path to Calvin dataset (default: `"/path/to/calvin/task_D_D"`)
* `calvin_config_path`: Path to Calvin models configuration directory (default: `"/path/to/calvin/calvin_models/conf"`)
* `eval_sequences_path`: Path to evaluation sequences JSON file (default: `"/path/to/calvin/eval_sequences.json"`)

For convenience, we provide a reference evaluation sequence file at `examples/simBenchmarks/calvin/eval_files/eval_sequences.json`, which can be used directly.

</details>
