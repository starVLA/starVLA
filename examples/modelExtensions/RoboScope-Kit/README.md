# RoboScope Kit — Accelerated Evaluation Examples for StarVLA

Optional single-command, accelerated evaluation examples for StarVLA checkpoints powered by [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit>=0.14.0`).

All primary StarVLA evaluation workflows under [`examples/simBenchmarks/`](../../simBenchmarks/) remain untouched. Each adapter here is a minimal `Policy` wrapper around StarVLA's `PolicyServerWrapper` (91–132 lines) that reproduces the exact preprocessing, normalization, and action contract of the corresponding native evaluator while providing one-command runtime builds, split-environment Python 3.10 support, and opt-in multi-worker / multi-replica GPU acceleration.

## Directory Layout

```text
examples/modelExtensions/RoboScope-Kit/
├── README.md
├── libero/
│   ├── roboscope_libero_policy.py
│   └── eval_libero_roboscope.sh
├── robotwin/
│   ├── roboscope_robotwin_policy.py
│   └── start_eval_roboscope.sh
├── calvin/
│   ├── roboscope_calvin_policy.py
│   └── eval_calvin_roboscope.sh
└── robodojo/
    ├── roboscope_robodojo_policy.py
    └── start_eval_roboscope.sh
```

Unit tests for all four adapters and launchers live in `tests/test_{libero,robotwin,calvin,robodojo}_roboscope_policy.py`.

---

## Performance & Parity Highlights

Comparisons below use public Hugging Face checkpoints, matching the native StarVLA evaluator protocol on each benchmark.

| Benchmark | Suite & Scope | Public Checkpoint (HF) | Native vs Kit Parity | Eval Speedup (Default `K1/G1` / Parallel) |
| --- | --- | --- | --- | --- |
| [**LIBERO**](#libero) | `libero_goal` (10×50 = 500 eps, 1× RTX 4090 48G) | [`StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1`](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) | **483/500 (96.60%) vs 483/500 (96.60%)** — **500/500 (100%)** episode match | **`1.12×`** (`K1/G1`, 31.9 vs 35.6 min) / **`9.07×`** (`K12/G3 --cuda-mps`, **3.9 min**, 487/500) |
| [**RoboTwin 2.0**](#robotwin-20) | `demo_clean` (5×10, 50×10 = 500, 50×100 = 5,000 eps) & full `demo_randomized` (50×100 = 5,000 eps) | [`StarVLA/Qwen3-VL-OFT-Robotwin2`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2) / [`StarVLA/Qwen3-VL-OFT-RoboTwin2-All`](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All) | `demo_clean`: **35/50 vs 35/50** (**50/50**), **232/500 vs 232/500**, **2,313/5,000 vs 2,313/5,000** exact outcome/step match; `demo_randomized`: **87.56%** vs 88.32% official (0/5,000 train overlap); paired native check **16/40 vs 16/40** | **`2.32×`** (`K1/G1`, 12.3 vs 28.5 min) / **`13.2×`** (1× 4090, 500 eps: 7.0 h → **31.9 min**) / **`15.8×`** (4× PRO 5000, 5,000 eps: 17.5 h → **66.4 min**); 5,000-ep `demo_randomized` `K8/G1` in 290.7 min |
| [**CALVIN**](#calvin) | `task_D_D` (100-seq seeded A/B + full 1,000-seq, 1× RTX 4090 24G) | [`Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D`](https://huggingface.co/Simplicissimus-S/StarVLA-QwenGR00T_Qwen2.5-VL-3B-Instruct-Action_calvin_D_D) @ `962182b` | Seed `0`: **avg len 3.67 vs 3.67** (**100/100** exact chain-length match); 1,000-seq `K8/G1`: **avg len 3.841** | `K1/G1` ~**1.05×** vs WebSocket / `K8/G1` ~**1.8×** faster than `K1/G1` |
| [**RoboDojo**](#robodojo) | `arx_x5` `insert_tubes` (seeds 0–2, 50 eps each) + `arx_x5_randomized` (1× RTX 4090 D 24G) | [`StarVLA/Qwen3vl4b-OFT-RoboDojo`](https://huggingface.co/StarVLA/Qwen3vl4b-OFT-RoboDojo) @ `97123d6` | Offline **bit-identical** vs XPolicyLab `7e0fd28`; seed-1 2×50 **32/100 (46.6) vs 33/100 (46.2)**; 3-seed mean **42.7% vs 44.3%** (leaderboard 40.67%); 0/60 eval–train overlap | **`1.7×`** faster wall time at `K1/G1` (1,719–2,068 s vs 2,983–3,517 s) |

<details>
<summary><b>Detailed per-benchmark A/B tables &amp; measurement notes</b></summary>

#### LIBERO (`libero_goal`, 10 tasks × 50 episodes = 500 episodes, 1× RTX 4090 48 GiB)

| Evaluation Path | Successes / 500 | Success Rate | Episode Match vs WebSocket | Eval Time | Wall Time | Throughput (`steps / eval_s`) | Mean GPU Util | Peak VRAM | Speedup (Eval / Wall) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WebSocket (`run_policy_server.sh` + `eval_libero.py`) | 483 / 500 | 96.60% | baseline | 2,137.0 s (35.6 min) | 2,155.4 s (35.9 min) | 26.0 steps/s | — | — | 1.00× / 1.00× |
| **RoboScope Kit Default `K1/G1`** | **483 / 500** | **96.60%** | **500 / 500 (100.0%)** | **1,915.5 s** (31.9 min) | **1,935 s** (32.3 min) | **29.0 steps/s** | 13.3% | ~7.8 GiB* | **1.12× / 1.11×** |
| RoboScope Kit Parallel `K12/G3 --cuda-mps`** | 487 / 500 | 97.40% | 490 / 500 (98.0%) | **235.5 s** (3.9 min) | **351 s** (5.9 min) | **234.1 steps/s** | **90.4%** | 29.8 GiB | **9.07× / 6.14×** |

- `*` Policy replica footprint at `K1/G1` is ~7.8 GiB (total GPU memory during that run included an unrelated residual process at 16.6 GiB combined).
- `**` `K12/G3 --cuda-mps` set `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` across 3 replicas; the `97.4%` vs `96.6%` (`490/500`) shift reflects LIBERO's per-process `env.reset()` RNG sensitivity across multiple workers.

#### RoboTwin 2.0 (`demo_clean` 5×10 / full 50×10 / full 50×100 + full `demo_randomized` 50×100)

| Benchmark | Evaluation Path | Success | Seed / Outcome / Step Match | Total Steps | Eval Time | Wall Time | Throughput | Peak VRAM | Speedup (Eval / Wall) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `demo_clean` (5×10, 1× 4090) | WebSocket (`server_policy.py` + `eval.sh`, video off) | 35 / 50 (70.0%) | baseline | 13,810 | 1,711.6 s (28.5 min) | 1,727.8 s (28.8 min) | 8.1 steps/s | — | 1.00× / 1.00× |
| `demo_clean` (5×10, 1× 4090) | **RoboScope Kit Default `K1/G1`** | **35 / 50 (70.0%)** | **50/50 · 50/50 · 50/50** | **13,810** | **737.4 s** (12.3 min) | **758.0 s** (12.6 min) | **18.7 steps/s** | 12.8 GiB | **2.32× / 2.28×** |
| `demo_clean` (5×10, 1× 4090) | **RoboScope Kit Parallel `K8/G1`** | **35 / 50 (70.0%)** | **50/50 · 50/50 · 50/50** | **13,810** | **124.1 s** (2.1 min) | **143.3 s** (2.4 min) | **111.3 steps/s** | 35.9 GiB | **13.80× / 12.06×** |
| `demo_clean` (50×10, 1× 4090)* | **RoboScope Kit `K8/G1`** vs official StarVLA eval | **232 / 500** vs 232 / 500 | **500/500** outcome/step match | — | **1,916 s** (31.9 min) vs 25,238 s (7.0 h) | — | **110.2** vs 8.4 steps/s | — | **13.2×** / — |
| `demo_clean` (50×100, 4× PRO 5000)* | **RoboScope Kit `K60/G8`** vs official 4-GPU StarVLA eval | **2,313 / 5,000** vs 2,313 / 5,000 | **5,000/5,000** outcome/step match | — | **3,985 s** (66.4 min) vs 63,036 s (17.5 h) | — | — | — | **15.8×** / — |
| `demo_randomized` (50×100, 1× 4090) | **RoboScope Kit `K8/G1`** (`Qwen3-VL-OFT-RoboTwin2-All`) | **4,378 / 5,000 (87.56%)** vs 88.32% official Hard mean | 0/5,000 train overlap; paired 4-task native check **16/40 vs 16/40** | 1,269,341 | 17,441.7 s (290.7 min) | — | 72.8 steps/s | 38.4 GiB | — |

- `*` Full 50-task `demo_clean` runs (500 eps on 1× RTX 4090 and 5,000 eps on 4× RTX PRO 5000) use the same public `StarVLA/Qwen3-VL-OFT-Robotwin2` checkpoint and are reported in the [RoboScope Kit technical report](https://arxiv.org/abs/2611.03850) and [`docs/results.md`](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/docs/results.md#robotwin-easy).

#### CALVIN (`task_D_D`, first 100 official sequences + full 1,000 sequences, 1× RTX 4090 24 GiB)

| Evaluation Path | Seed | 5/5 Chains | Avg Len | Task 1–5 Success (%) | Same Chain Length vs WebSocket | Time (shared GPU) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| WebSocket (`server_policy.py --seed 0` + `eval_calvin.py`) | 0 | 63 / 100 | **3.67** | 88 / 80 / 69 / 67 / 63 | baseline | 958 s (client) |
| **RoboScope Kit `K1/G1`** (same seed via test-only wrapper) | 0 | **63 / 100** | **3.67** | 88 / 80 / 69 / 67 / 63 | **100 / 100** | 913 s eval / 935 s wall |
| WebSocket (`server_policy.py` + `eval_calvin.py`) | none | 60 / 100 | 3.65 | 90 / 77 / 71 / 67 / 60 | baseline | 993 s (client) |
| RoboScope Kit `K1/G1` | none | 63 / 100 | 3.80 | 90 / 83 / 73 / 71 / 63 | 80 / 100 | 1,014 s eval |
| RoboScope Kit `K8/G1` | none | 59 / 100 | 3.58 | 88 / 79 / 68 / 64 / 59 | 78 / 100 | 561 s eval |
| RoboScope Kit `K8/G1` (full 1,000 sequences) | none | 605 / 1,000 | **3.841** | 92.5 / 84.7 / 77.0 / 69.4 / 60.5 | — | 5,718 s eval |

#### RoboDojo (`insert_tubes`, 50 layouts per seed, `StarVLA/Qwen3vl4b-OFT-RoboDojo`, 1× RTX 4090 D 24 GB)

| Layout Seed | XPolicyLab (`7e0fd28`): Success (Score) | RoboScope Kit `K1/G1`: Success (Score) | Notes |
| --- | ---: | ---: | --- |
| 0 | 30 / 50 (68.0) | 28 / 50 (64.8) | Kit served from Python 3.10 StarVLA env |
| 1 | 15 / 50 (45.6) and 18 / 50 (46.8) | 19 / 50 (51.2) and 13 / 50 (42.0) | Wall time: Kit 1,719 / 2,068 s vs XPolicyLab 2,983 / 3,517 s (1.7× faster) |
| 2 | 20 / 50 (54.8) | 20 / 50 (54.8) | — |
| **Mean of seeds 0–2** | **44.3% (56.3)** | **42.7% (55.4)** | RoboDojo leaderboard StarVLA-OFT (seeds 0–2): 40.67% (52.8) |

</details>

---

## Shared Environment Setup

`roboscope-kit>=0.14.0` requires **Python 3.11+** (Linux x86_64 with `conda` or `micromamba`; CALVIN also uses `uv`). Because StarVLA's default environment uses Python 3.10, install `roboscope-kit` in a lightweight Python 3.12 environment once:

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install "roboscope-kit>=0.14.0"
```

- **Split-environment execution (Python 3.10 StarVLA):** `roboscope eval` automatically injects `roboscope_kit` onto `--policy`'s `PYTHONPATH`, so your existing Python 3.10 `starVLA` environment does **not** need `roboscope-kit` installed — only `msgpack` (already pulled in by `deepspeed` in `requirements.txt`; run `pip install msgpack` inside `starVLA` if missing).
- **Single-environment option (Python 3.11+):** If your `starVLA` environment already uses Python 3.11+, install `roboscope-kit>=0.14.0` directly inside `starVLA` and omit `/path/to/starVLA/bin/python` / `STARVLA_PYTHON` in the commands below.
- **Git cleanliness:** `roboscope build <benchmark> ./<dir>` writes a `*` `.gitignore` inside `./<dir>`, and `roboscope-kit>=0.12.1` writes a `*` `.gitignore` inside the default `./roboscope-runs/` output directory, so running from the StarVLA repository root leaves `git status` clean without modifying StarVLA's root `.gitignore`. Omit `./<dir>` to share one runtime under `~/.roboscope/benchmarks/<benchmark>`.
- **Safe defaults & opt-in acceleration:** Every launcher script defaults to `--concurrency 1 --replicas 1` (`K1/G1`, autotune off) for deterministic single-worker evaluation and low VRAM usage. Scale up by passing `--concurrency K --replicas G` (optionally `--cuda-mps`) or enabling autotune (`AUTOTUNE=1` / `--autotune`).

---

## Benchmarks

Run all commands below **from the StarVLA repository root**.

### LIBERO

Original workflow: [`examples/simBenchmarks/LIBERO/README.md`](../../simBenchmarks/LIBERO/README.md).

**1. Build runtime once:**

```bash
roboscope build libero ./libero
```

**2. Evaluate (wrapper script or direct `roboscope eval`):**

```bash
# Single suite via wrapper (default K1/G1; auto-detects ./libero or ~/.roboscope)
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=/path/to/steps_30000_pytorch_model.pt \
TASK_SUITE_NAME=libero_goal \
bash examples/modelExtensions/RoboScope-Kit/libero/eval_libero_roboscope.sh

# High-throughput parallel evaluation on a high-VRAM GPU (e.g. RTX 4090 48 GiB)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=/path/to/steps_30000_pytorch_model.pt \
TASK_SUITE_NAME=libero_goal \
bash examples/modelExtensions/RoboScope-Kit/libero/eval_libero_roboscope.sh \
    --concurrency 12 --replicas 3 --cuda-mps
```

Or invoke `roboscope eval` directly (omit `libero_goal` to run all four suites: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`):

```bash
roboscope eval libero libero_goal \
  --runtime ./libero \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/steps_30000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/modelExtensions/RoboScope-Kit/libero/roboscope_libero_policy.py"
```

- **Released `Qwen3-VL-PI-LIBERO-4in1` checkpoint:** pass `USE_CANONICAL_FORWARD=false` to `eval_libero_roboscope.sh` (or `--config-override framework.action_model.diffusion_model_cfg.use_canonical_forward=false` inside `--policy`).
- **Wrapper environment variables:** `CKPT` (required), `STARVLA_PYTHON`, `TASK_SUITE_NAME` (space-separated suites; empty runs all 4), `NUM_TRIALS_PER_TASK`, `UNNORM_KEY`, `USE_CANONICAL_FORWARD` (`true|false`), `CONFIG_OVERRIDE` (space-separated `KEY=VALUE`), `USE_BF16=0`, `RUNTIME`, `OUTPUT_DIR`, `AUTOTUNE=1`. Any extra `roboscope eval` flags (e.g. `--quick-test`, `--episodes N`, `--concurrency`, `--replicas`, `--cuda-mps`) are forwarded directly.

---

### RoboTwin 2.0

Original workflow: [`examples/simBenchmarks/Robotwin/README.md`](../../simBenchmarks/Robotwin/README.md).

**1. Build runtime once** (~45 GB; no manual RoboTwin clone or `eval_policy.py` patch needed):

```bash
roboscope build robotwin ./robotwin
```

**2. Evaluate (`demo_clean` or `demo_randomized`, `abs` joint-action mode):**

```bash
# Selected tasks at default K1/G1
STARVLA_PYTHON=/path/to/starVLA/bin/python \
bash examples/modelExtensions/RoboScope-Kit/robotwin/start_eval_roboscope.sh \
    -m demo_clean \
    -c /path/to/steps_40000_pytorch_model.pt \
    --tasks adjust_bottle,beat_block_hammer,click_bell,open_laptop,stack_blocks_two \
    --episodes 10

# All 50 tasks on demo_randomized with parallel workers on 1× 48 GiB GPU
STARVLA_PYTHON=/path/to/starVLA/bin/python \
bash examples/modelExtensions/RoboScope-Kit/robotwin/start_eval_roboscope.sh \
    -m demo_randomized \
    -c /path/to/steps_140000_pytorch_model.pt \
    --concurrency 8 --replicas 1
```

Or invoke `roboscope eval` directly:

```bash
roboscope eval robotwin demo_clean \
  --runtime ./robotwin \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/checkpoint.pt \
  --policy "/path/to/starVLA/bin/python examples/modelExtensions/RoboScope-Kit/robotwin/roboscope_robotwin_policy.py"
```

- **Verified seed pools (`robotwin2-native-step-lim-v3`):** Both `demo_clean` (`1000000+`) and `demo_randomized` (`100000+`, matching upstream `eval_policy.py --seed 0`) have **0 / 5,000** overlap with the official RoboTwin 2.0 training demonstrations and use deterministic per-seed instruction sampling.
- **Wrapper flags & environment variables:** `-m/--mode` (`ROBOTWIN_MODE`, default `demo_clean`), `-c/--ckpt` (`CKPT`, required), `--autotune` (`AUTOTUNE=1`), `STARVLA_PYTHON`, `UNNORM_KEY`, `CONFIG_OVERRIDE` (space-separated `KEY=VALUE`), `ROBOTWIN_USE_BF16=0`, `RUNTIME`. Extra `roboscope eval` flags pass through.

---

### CALVIN

Original workflow: [`examples/simBenchmarks/calvin/README.md`](../../simBenchmarks/calvin/README.md).

**1. Build runtime once** (no CALVIN dataset download required — `roboscope build calvin` assembles the environment D config from pinned `mees/calvin` `fa03f01` and SHA-256-verifies the official 1,000 sequences):

```bash
roboscope build calvin ./calvin
```

**2. Evaluate:**

```bash
# Default K1/G1 via wrapper (pass --concurrency 8 --replicas 1 for ~1.8x speedup)
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CKPT=/path/to/checkpoints/steps_30000_pytorch_model.pt \
bash examples/modelExtensions/RoboScope-Kit/calvin/eval_calvin_roboscope.sh
```

Or invoke `roboscope eval` directly:

```bash
roboscope eval calvin task_D_D \
  --runtime ./calvin \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/checkpoints/steps_30000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/modelExtensions/RoboScope-Kit/calvin/roboscope_calvin_policy.py"
```

- **Protocol:** All suites (`task_D_D`, `task_ABC_D`, `task_ABCD_D`) evaluate the fixed 1,000 five-subtask sequences from CALVIN's `get_sequences(1000)` (1,000/1,000 identical to `examples/simBenchmarks/calvin/eval_files/eval_sequences.json`, 360-step limit per subtask, hand-defined initial conditions). Use `--episodes N` (or `NUM_SEQUENCES=N`) for the first `N` sequences.
- **Legacy `data_mix: calvin_task_D_D` checkpoints:** `starVLA_dev` registers this mixture as `calvin_task_D_D_v3.0`. If a checkpoint's `config.yaml` still specifies `calvin_task_D_D`, update that key to `calvin_task_D_D_v3.0` in a copy of the checkpoint directory (until `PolicyNormProcessor` applies `config_overrides`).
- **Wrapper environment variables:** `CKPT` (required), `STARVLA_PYTHON`, `CALVIN_SUITE` (default `task_D_D`), `NUM_SEQUENCES`, `UNNORM_KEY`, `CONFIG_OVERRIDE`, `USE_BF16=0`, `RUNTIME`, `OUTPUT_DIR`, `AUTOTUNE=1`.

---

### RoboDojo

Original workflow: [`examples/simBenchmarks/RoboDojo/README.md`](../../simBenchmarks/RoboDojo/README.md).

**1. Build runtime once** (Linux x86_64 with glibc 2.35+ and NVIDIA RTX GPU; ~41 GB of assets; asks to accept the [NVIDIA Omniverse license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html), or pass `--accept-licenses` in non-interactive shells):

```bash
roboscope build robodojo ./robodojo
```

**2. Evaluate:**

```bash
# Evaluate specific tasks on arx_x5 (or -s arx_x5_randomized) at default K1/G1
STARVLA_PYTHON=/path/to/starVLA/bin/python \
CONFIG_OVERRIDE="framework.qwenvl.base_vlm=/path/to/Qwen3-VL-4B-Instruct" \
bash examples/modelExtensions/RoboScope-Kit/robodojo/start_eval_roboscope.sh \
    -s arx_x5 \
    -c /path/to/Qwen3vl4b-OFT-RoboDojo/checkpoints/steps_100000_pytorch_model.pt \
    --tasks insert_tubes,build_tower --episodes 10
```

Or invoke `roboscope eval` directly:

```bash
roboscope eval robodojo arx_x5 \
  --runtime ./robodojo \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/Qwen3vl4b-OFT-RoboDojo/checkpoints/steps_100000_pytorch_model.pt \
  --policy "/path/to/starVLA/bin/python examples/modelExtensions/RoboScope-Kit/robodojo/roboscope_robodojo_policy.py"
```

- **Protocol & episode counts:** `arx_x5` runs the 42 base tasks (1,800 episodes: 30 tasks × 50 + 12 Generalization tasks × 25) and `arx_x5_randomized` runs the 12 `_random` variants (300 episodes: 12 × 25), both on layout seed 1. RoboDojo's official summary (`scripts/internal/summarize_result.py`) merges 25 base + 25 `_random` episodes for those 12 tasks into 42 × 50 = 2,100 episodes; matching the published tables therefore requires running both suites, merging those 12 tasks (25 + 25), and matching the layout seed.
- **Layout-seed sensitivity & stochasticity:** Isaac Sim episodes are non-deterministic run to run, and success rates vary strongly across RoboDojo's layout seeds (e.g., `insert_tubes`: 60%, 30–36%, and 40% for seeds 0, 1, and 2). Compare runs on the same layout seed (Kit uses seed 1; `robodojo.sh` defaults to seed 0; the RoboDojo leaderboard averages seeds 0–2). Only `Qwen3vl4b-OFT-RoboDojo` has been evaluated with this adapter so far.
- **Wrapper flags & environment variables:** `-s/--suite` (`ROBODOJO_SUITE`, default `arx_x5`), `-c/--ckpt` (`CKPT`, required), `--autotune` (`AUTOTUNE=1`), `STARVLA_PYTHON`, `UNNORM_KEY` (default `arx_x5`), `EXECUTE_HORIZON` (default `16`), `CONFIG_OVERRIDE`, `ROBODOJO_USE_BF16=0`, `RUNTIME`.

---

## Adding a New Benchmark

To add RoboScope Kit fast-evaluation support for another StarVLA benchmark without modifying its primary workflow:

1. Create `examples/modelExtensions/RoboScope-Kit/<benchmark>/` with:
   - `roboscope_<benchmark>_policy.py`: minimal `roboscope_kit.Policy` wrapping `PolicyServerWrapper` (`REPO_ROOT = Path(__file__).resolve().parents[4]`, `os.chdir(REPO_ROOT)`, `--no-bf16`, `--unnorm-key`, repeatable `--config-override`).
   - A thin launcher script defaulting to `--concurrency 1 --replicas 1` (`K1/G1`, autotune off), auto-detecting `./<benchmark>/benchmark-manifest.json`, and forwarding extra `roboscope eval` flags.
2. Add isolated unit tests in `tests/test_<benchmark>_roboscope_policy.py` covering preprocessing/postprocessing parity, `PolicyCapabilities`, CLI flags, `REPO_ROOT` resolution, and launcher argument forwarding (keeping any fallback `roboscope_kit` stub scoped via `mock.patch.dict`).
3. Verify single-GPU A/B parity against the native StarVLA evaluator with a public Hugging Face checkpoint and add a section + row to this README.
4. Add a one-line optional fast-evaluation callout quote to `examples/simBenchmarks/<Benchmark>/README.md` linking to this README.
