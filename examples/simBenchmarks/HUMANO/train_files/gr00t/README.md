# HUMANO Training and Evaluation

This guide covers training and evaluating GR00T N1.7 on HUMANO with starVLA. Use one checkpoint per suite for ID and OOD evaluation, or train jointly on the full dataset. Evaluation runs complete suites with suite-specific checkpoints.

Run commands from the **starVLA repository root** unless stated otherwise.

The published `gr00t-starvla` directories use standard starVLA checkpoints for loading, evaluation and further training. The original `gr00t` directories remain available for NVIDIA/HUMANO users. To import an additional checkpoint, follow [single-checkpoint conversion](#native-starvla-checkpoints).

- **starVLA environment**: loads checkpoints, trains the policy and serves inference.
- **HUMANO environment**: runs simulation and computes task metrics.

## 0. Environment Setup

### starVLA policy environment

Set the path below to your starVLA checkout. Create its policy environment inside that directory using Python 3.10 and the upstream requirements:

```bash
cd /path/to/starVLA
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt msgpack "websockets>=15"
uv pip install --no-deps -e .
export STARVLA_ROOT="$PWD"
export STARVLA_PYTHON="$STARVLA_ROOT/.venv/bin/python"
```

CosmosGR00T can use PyTorch SDPA without FlashAttention. For the FlashAttention backend used by the reported evaluation, follow starVLA's CUDA-compatible FlashAttention installation instructions before running inference. Keep the attention backend fixed when comparing results.

### HUMANO simulator environment

Clone [HUMANO](https://github.com/Symbiosis-Robotics/HUMANO) into a separate directory. Set `HUMANO_ROOT` to its absolute path; use an existing checkout if it is already installed.

```bash
export HUMANO_ROOT=/absolute/path/to/HUMANO
git clone https://github.com/Symbiosis-Robotics/HUMANO.git "$HUMANO_ROOT"
cd "$HUMANO_ROOT"
uv sync --locked --python 3.10 --no-install-package nvidia-curobo
source .venv/bin/activate
bash scripts/setup/install_curobo.sh
python scripts/setup/download_model.py
humano-eval --help
```

Follow the [HUMANO installation guide](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/install.md) for system prerequisites, Isaac Sim and the supported runtime. Before simulation evaluation, install the robot and scene assets using the [simulation resources guide](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/data/resources.md). Task datasets and simulation resources are separate downloads.

Copy `.env.sample` to `.env` in the HUMANO checkout and configure resource paths for your machine. After accepting the NVIDIA Omniverse EULA, set `OMNI_KIT_ACCEPT_EULA=YES` in that local `.env` for unattended Isaac startup. HUMANO loads this file before starting the simulator.

Return to the starVLA environment for checkpoint downloads, model loading and training:

```bash
cd "$STARVLA_ROOT"
source .venv/bin/activate
export HUMANO_DATA="$HUMANO_ROOT/data"
```

Model training runs in starVLA; simulation dependencies and assets are needed for evaluation. The evaluation launcher uses `$HUMANO_ROOT/.venv/bin/python` for simulation and `$STARVLA_PYTHON` for policy inference.

## 1. Download Checkpoints

HUMANO uses one GR00T N1.7 checkpoint per suite. Evaluate each task with the checkpoint trained on its suite. Keep that checkpoint fixed across ID and OOD. The release layout below uses checkpoints converted for `framework.name: CosmosGR00T`, with their backbone and action-head capabilities recorded in the saved configuration. [suite_checkpoints.yaml](suite_checkpoints.yaml) maps suite names to local directories under the downloaded checkpoint root:

| Suite | Checkpoint directory |
| --- | --- |
| Basic | `basic/gr00t-starvla` |
| Advanced | `advanced/gr00t-starvla` |
| Condition | `condition/gr00t-starvla` |
| Goal | `goal/gr00t-starvla` |
| Long | `long/gr00t-starvla` |
| Movement | `movement/gr00t-starvla` |
| Object | `object/gr00t-starvla` |
| Spatial | `spatial/gr00t-starvla` |

From the starVLA checkout with its environment active:

```bash
export CHECKPOINT_ROOT="$PWD/checkpoints/HUMANO-models"
hf download Symbiosis-Robotics/HUMANO-models \
    --include "basic/gr00t-starvla/*" --local-dir "$CHECKPOINT_ROOT"
recipe=examples/simBenchmarks/HUMANO/train_files/gr00t
export SUITE=basic
CHECKPOINT=$(python "$recipe/select_checkpoint.py" "$SUITE" "$CHECKPOINT_ROOT") || exit 1
export CHECKPOINT
```

Keep each converted run's `config.yaml`, `dataset_statistics.json`, `conversion.json` and weight file together. The published `<suite>/gr00t-starvla` checkpoints are already converted and load directly; no additional conversion or runtime parameter-name mapping is required. Use the [conversion script](#native-starvla-checkpoints) only when starting from a native NVIDIA/HUMANO checkpoint. Converted CosmosGR00T runs use `final_model/pytorch_model.pt`; standard starVLA `.safetensors` files are also supported with a matching CosmosGR00T configuration. The selector prefers `.pt` when both are present. The selector returns the weight file. Configurations contain the converted architecture and data transforms and reference `nvidia/Cosmos-Reason2-2B` at revision `9ce19a195e423419c349abfc86fd07178b230561`. Obtain access to that gated repository first, or supply an authorized local Cosmos directory through `--backbone-path` / `GR00T_BACKBONE_PATH`. Only its configuration/tokenizer/processor files are required; base Cosmos weights are not loaded.

### Prepare suite data

Each task package contains training demonstrations, ID/OOD evaluation episodes and frozen bindings. Define this helper in the active starVLA shell to download all task packages and the matching checkpoint for a suite. It uses HUMANO's installed environment for the official dataset downloader, then returns to the starVLA environment for the model download.

```bash
prepare_suite() (
    set -e
    suite="$1"
    (
        cd "$HUMANO_ROOT"
        source .venv/bin/activate
        bash scripts/download_dataset.sh --suite "$suite"
    )
    hf download Symbiosis-Robotics/HUMANO-models \
        --include "$suite/gr00t-starvla/*" --local-dir "$CHECKPOINT_ROOT"
)
```

The downloader extracts data into `$HUMANO_DATA/train/<suite>/<task>/` and `$HUMANO_DATA/eval/<condition>/<suite>/<task>/`, with frozen bindings under `$HUMANO_DATA/cache/bindings/`. See the [HUMANO data guide](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/data/README.md) for mirrors and dataset layout.

## 2. Load the Model

Use `load_checkpoint.py` to inspect the selected standard weight file in the starVLA environment:

```bash
export GR00T_BACKBONE_PATH="${GR00T_BACKBONE_PATH:-nvidia/Cosmos-Reason2-2B}"
python "$recipe/load_checkpoint.py" --checkpoint "$CHECKPOINT" \
    --backbone-path "$GR00T_BACKBONE_PATH" --device cuda:0 --show-contract
```

For an existing local Cosmos directory, add `--backbone-path /path/to/Cosmos-Reason2-2B`. The loader performs strict restoration and reports the tensor count and modality contract. To load from Python:

```python
from starVLA.model.framework.base_framework import baseframework
from deployment.model_server.policy_wrapper import PolicyServerWrapper

model = baseframework.from_pretrained(checkpoint)  # Retains source storage precision for training.
policy = PolicyServerWrapper(checkpoint, device="cuda:0", use_bf16=True)
```

Inference explicitly uses BF16, matching the original GR00T policy. Advanced's stored FP32 weights remain FP32 when loaded for training. The HUMANO server applies BF16 inference automatically. See [Single-task smoke/debug](#single-task-smokedebug) for a real-sample forward check.

## 3. Training

Training is optional when evaluating existing checkpoints. The native starVLA trainer accepts raw HUMANO data via these registered mixtures:

| Scope | `datasets.vla_data.data_mix` |
| --- | --- |
| Basic | `humano_basic` |
| Advanced | `humano_advanced` |
| Condition | `humano_condition` |
| Goal | `humano_goal` |
| Long | `humano_long` |
| Movement | `humano_movement` |
| Object | `humano_object` |
| Spatial | `humano_spatial` |
| Full dataset (100 suite/task entries) | `humano_all` |

### Train one suite

Extract all task packages for the selected scope. `HUMANO_DATA` is the directory containing `train/<suite>/<task>/{data,meta,videos}`. The example defaults to Basic. The launcher reads the converted checkpoint's complete configuration, including its architecture and data transforms. Set the initialization checkpoint and training duration explicitly:

```bash
export HUMANO_DATA="$HUMANO_ROOT/data"
export SUITE=basic
prepare_suite "$SUITE"
export TRAIN_STEPS=20000
CHECKPOINT=$(python "$recipe/select_checkpoint.py" "$SUITE" "$CHECKPOINT_ROOT")
bash "$recipe/train_starvla.sh" "$CHECKPOINT" "$HUMANO_DATA" "$TRAIN_STEPS" \
    --datasets.vla_data.data_mix "humano_${SUITE}" \
    --framework.qwenvl.base_vlm "$GR00T_BACKBONE_PATH" \
    --run_id "cosmos_gr00t_${SUITE}_finetune"
```

`TRAIN_STEPS` counts optimizer steps. The example uses 20,000, matching the per-suite optimization-step budget in the HUMANO report. Starting from a released suite checkpoint performs an additional 20,000 fine-tuning steps with a fresh optimizer. This is a training interface example; the batch size, learning rate and image augmentation are not the published training recipe. Evaluation episode lengths are separate and come from HUMANO's task manifests.

### Switch to another suite

Change `SUITE` to any of the eight names above. Select its checkpoint and data mixture together; for example:

```bash
export SUITE=advanced
prepare_suite "$SUITE"
CHECKPOINT=$(python "$recipe/select_checkpoint.py" "$SUITE" "$CHECKPOINT_ROOT")
bash "$recipe/train_starvla.sh" "$CHECKPOINT" "$HUMANO_DATA" "$TRAIN_STEPS" \
    --datasets.vla_data.data_mix "humano_${SUITE}" \
    --framework.qwenvl.base_vlm "$GR00T_BACKBONE_PATH" \
    --run_id "cosmos_gr00t_${SUITE}_finetune"
```

### Single-task smoke/debug

Use `humano_box_lifting` only to check data loading and the training interface. The following runs one optimizer step on a single Basic task; use `humano_basic` for suite training.

```bash
prepare_suite basic
BASIC_CHECKPOINT=$(python "$recipe/select_checkpoint.py" basic "$CHECKPOINT_ROOT")
bash "$recipe/train_starvla.sh" "$BASIC_CHECKPOINT" "$HUMANO_DATA" 1 \
    --datasets.vla_data.data_mix humano_box_lifting \
    --framework.qwenvl.base_vlm "$GR00T_BACKBONE_PATH" \
    --run_id cosmos_gr00t_box_smoke
```

For a differentiable forward pass and inference without updating parameters:

```bash
python "$recipe/check_checkpoint.py" "$BASIC_CHECKPOINT" \
    "$HUMANO_DATA/train/basic/G1WholebodyGroundBoxPickTeleop" --check-forward
```

### Joint training on all suites

Download all suites and explicitly select the initialization checkpoint:

```bash
(
    cd "$HUMANO_ROOT"
    source .venv/bin/activate
    bash scripts/download_dataset.sh --suite all
)
export INIT_CHECKPOINT=/absolute/path/to/selected-run/final_model/pytorch_model.pt
bash "$recipe/train_starvla.sh" "$INIT_CHECKPOINT" "$HUMANO_DATA" "$TRAIN_STEPS" \
    --datasets.vla_data.data_mix humano_all \
    --framework.qwenvl.base_vlm "$GR00T_BACKBONE_PATH" \
    --run_id cosmos_gr00t_humano_all
```

The launcher calls `starVLA.training.train_starvla`. Set learning rate, batch size and training duration for your experiment; image preprocessing is deterministic. The provided YAML supplies training defaults for conversion, while the exported run configuration contains the complete model and data settings. This is an interface example, not the published training recipe. Every task entry has mixture weight 1.0; starVLA's mixture sampler controls sampling. The HUMANO adapter normalizes the 46-dimensional states and 40-step, 78-dimensional action labels using `datasets.vla_data.state_action_transform` and the checkpoint statistics in `dataset_metadata`. The unmodified trainer compares labels directly with the model's `normalized_actions`.

For later starVLA `.pt` or `.safetensors` weights, pass the weight file to the training launcher. It reads the saved run configuration and sets `trainer.pretrained_checkpoint`. Retain `config.yaml`, `dataset_statistics.json` and the matching Cosmos processor/configuration; the original native checkpoint is no longer required. This starts a fresh optimizer and does not resume the original NVIDIA optimizer/scheduler. See [checkpoint format and training differences](#native-starvla-checkpoints).

## 4. Evaluation

The evaluation launcher passes the selected HUMANO suite manifest without a step-limit override. HUMANO reads each task's `evaluation_time_budget` from that manifest and converts it to execution steps using the simulation timestep. No episode-step setting is needed. The manifest also supplies task membership and the Movement constructor settings; leave `--max-episode-steps` unset to retain the standard task budgets.

Each suite uses its own GR00T checkpoint from [Symbiosis-Robotics/HUMANO-models](https://huggingface.co/Symbiosis-Robotics/HUMANO-models). The following workflow downloads the suite's model and task data, then evaluates all its tasks using the standard evaluation settings.

From the starVLA checkout with its policy environment activated, set absolute paths:

```bash
export STARVLA_ROOT="$PWD"
export STARVLA_PYTHON=$(python -c 'import sys; print(sys.executable)')
export HUMANO_ROOT=/absolute/path/to/HUMANO
export CHECKPOINT_ROOT="$STARVLA_ROOT/checkpoints/HUMANO-models"
export GR00T_BACKBONE_PATH="${GR00T_BACKBONE_PATH:-nvidia/Cosmos-Reason2-2B}"
export EVAL_ROOT="$STARVLA_ROOT/results/humano_cosmos_gr00t"
export GPU_IDS=0,1  # example: one policy/simulator lane on each of two GPUs
export PYTHONPATH="$STARVLA_ROOT:$HUMANO_ROOT/src"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export MUJOCO_GL=egl
recipe="$STARVLA_ROOT/examples/simBenchmarks/HUMANO/train_files/gr00t"
```

`--gpu-ids` is an **ordered process-to-GPU mapping**, not a list of distinct GPUs. Each entry creates one evaluation process group (a policy service and simulator); the value assigns that group to a physical GPU. Repeated IDs run multiple independent groups on the same card. The process-group count is the number of entries, not the number of distinct GPU IDs.

| `GPU_IDS` / `--gpu-ids` | Evaluation process groups | Physical GPUs | Assignment |
| --- | --- | --- | --- |
| `0,1` | 2 | 2 | One group on each GPU |
| `0,0` | 2 | 1 | Both groups on GPU 0 |
| `0,0,1,1` | 4 | 2 | Two groups on each GPU |
| `0,1,2,3` | 4 | 4 | One group on each GPU |

Each group runs its own policy and simulator, with policy inference, Isaac rendering and Kit assigned to the same GPU. Sharing a card increases memory usage because each group loads its own model and simulation instance.

The launcher splits episode indices within **every task** in the selected suite. With 25 episodes and two groups, one group runs episodes 0–12 and the other runs 13–24 for each task. It does not assign different tasks or suites to different GPUs. `--num-episodes 25` means 25 episodes per task across all groups, not 25 per group.

The list length sets the parallel job count when `--parallel-jobs` is omitted. If both options are given, `--parallel-jobs` must match the list length. With at least two groups, the managed launcher waits for completion and stops its services before the next suite starts. The single-group tmux launcher has a different lifecycle and is not used by the sequential loops below.

### Step 1. Prepare the Data

Use the `prepare_suite` helper from [Prepare suite data](#prepare-suite-data) to download and extract all tasks in the selected suite together with its checkpoint. It includes the frozen evaluation bindings required for ID/OOD evaluation.

### Step 2. Run Parallel Suite Evaluation

Define the evaluation function in the same shell:

```bash
evaluate_suite() {
    bash "$STARVLA_ROOT/examples/simBenchmarks/HUMANO/eval_files/evaluate_suite.sh" "$@"
}
```

Choose the suite and condition, then run the complete suite:

```bash
SUITE=basic
CONDITION=id  # or ood/lighting, for example
prepare_suite "$SUITE"
evaluate_suite "$SUITE" "$CONDITION"
```

`SUITE` selects both the task manifest and the checkpoint. `CONDITION` selects `data/eval/id` or `data/eval/ood/<dimension>`; the data root ends at the condition, not the suite. Each suite and condition writes to a separate output directory. The following commands run each suite's ID evaluation:

```bash
prepare_suite basic && evaluate_suite basic
prepare_suite advanced && evaluate_suite advanced
prepare_suite condition && evaluate_suite condition
prepare_suite goal && evaluate_suite goal
prepare_suite long && evaluate_suite long
prepare_suite movement && evaluate_suite movement
prepare_suite object && evaluate_suite object
prepare_suite spatial && evaluate_suite spatial
```

Alternatively, run all eight suites sequentially:

```bash
for suite in basic advanced condition goal long movement object spatial; do
    prepare_suite "$suite" && evaluate_suite "$suite" || break
done
```

### Results

Each task has 25 frozen evaluation episodes per condition. Check the parent shard manifest for completion and each shard's `summary.json`, `summary.csv`, evaluation-health records and per-task `eval_metrics.jsonl`. Aggregate successful/completed/planned episodes across shards before computing per-task rates; report missing episodes and execution errors separately. Suite success is the mean of its per-task success rates. Record checkpoint revision, dataset version, GPU layout and attention backend.

### OOD Evaluation

Set the second argument to `ood/<dimension>` and keep the same suite checkpoint. For example, run all seven OOD settings for Basic (replace `basic` with another prepared suite as needed):

```bash
for dimension in background camera distractor language lighting robot_initial sensor_noise; do
    evaluate_suite basic "ood/$dimension" || break
done
```

ID and each OOD setting write to separate output directories. Each suite uses its own checkpoint for both ID and OOD.

## 5. GR00T N1.7 Integration

### CosmosGR00T capabilities

starVLA's existing `CosmosGR00T` combines a Cosmos-Reason2 backbone with the shared GR00T flow-matching action head. Converted HUMANO checkpoints use this same framework, component factories and training/inference interfaces. The converter selects the capabilities required by the source checkpoint; defaults preserve existing CosmosGR00T behavior.

The action-head configuration in `framework.action_model`, including its DiT settings, controls these operations:

| Native checkpoint requirement | CosmosGR00T capability |
| --- | --- |
| Embodiment-specific state/action projections | `use_multi_embodiment` enables projection banks sized by `max_num_embodiments`; `embodiment_id` selects the bank. |
| Alternating image/non-image conditioning in the checkpoint's 32-layer DiT | `use_alternate_vl_dit` and `attend_text_every_n_blocks` select the attention schedule; `use_encoder_attention_mask` controls padding masks in ordinary attention; alternating attention always combines padding masks with the image/text split. |
| VL normalization and self-attention | `use_vl_layernorm` enables normalization; `use_vl_self_attention` enables the layers defined by `vl_self_attention_cfg`. |
| No future-vision tokens | `use_future_tokens: false` omits the embedding module; legacy configurations retain it even when `num_target_vision_tokens: 0`. |
| Frozen action-head components | `freeze_projector` and `freeze_diffusion_model` explicitly freeze the corresponding components and keep them in eval mode during training. |
| State history and training-time dropout | `state_history_length` and `state_dropout_prob` set the input history and dropout probability. |
| Native flow-matching time distribution | `time_sampling: scaled_beta` selects native sampling; `clipped_beta` retains the existing Cosmos default. |
| Model and dataset dimensions | `state_dim` and `action_dim` define model widths; optional `data_state_dim`, `data_action_dim` and `data_action_horizon` define data padding and returned action shape. |
| Head storage precision | `weight_dtype` preserves head storage precision. |

`framework.head_autocast_dtype` defaults to `float32`; converted native checkpoints set it to `null` to use the selected head dtype without an additional autocast context. An optional `action_mask` excludes padded action dimensions from the flow-matching loss. The converter also fills the existing `framework.qwenvl` settings for configuration-only initialization, retained language layers, frozen modules, precision and preprocessing. Original checkpoint parsing and parameter-prefix mapping happen during conversion; model execution uses the saved capabilities. See NVIDIA's [N1.7 configuration](https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/main/config.json) and [DiT implementation](https://github.com/NVIDIA/Isaac-GR00T/blob/n1.7-release/gr00t/model/modules/dit.py).

Input processing uses the Cosmos `Qwen3VLProcessor` and `build_qwenvl_inputs` entrypoint, with left padding, no generation prompt and checkpoint-configured language cleanup. The Cosmos interface applies `resize_with_pad` followed by `VideoResize`, `VideoCrop` and `VideoResize`. Training and policy adapters share `StateActionTransform` for normalization and action decoding, using the converted data configuration and checkpoint statistics. Per-key `clip_ranges` select N1.7 clipping at [-1, 1], while the existing q99 default remains [-2.2, 2.2]. CosmosGR00T returns normalized actions, which the standard `PolicyNormProcessor` decodes for HUMANO.

### Comparison with native GR00T N1.7

| Aspect | Native N1.7 and this integration |
| --- | --- |
| Model weights | Conversion maps `backbone.*` to `qwen_vl_interface.*` and `action_head.*` to `action_model.*`, preserving tensor shapes, dtypes and values; it does not retrain or initialize replacement parameters. |
| Inference contract | Preserve the checkpoint's modality order, normalization and action decoding. HUMANO uses current-frame observations, 46-dimensional states and 40-step absolute action chunks with 78 dimensions. |
| Training objective | Preserve N1.7 flow matching, Beta time sampling, state dropout and valid-action masking through the shared action head. |
| Training runtime | Use starVLA's trainer and data mixtures. The example is not an exact copy of the native training recipe: image preprocessing is deterministic, and optimizer/scheduler state is not imported. |
| Simulation | HUMANO still provides task execution and metrics; changing the policy implementation does not replace the simulator. |

The converter checks each source tensor against the loaded tensor after the two prefix mappings and rejects changes in dtype or values. This check covers weight conversion; it does not establish identical closed-loop trajectories or training runs.

### Native starVLA checkpoints

The [conversion script](../../convert_checkpoint.py) recognizes native NVIDIA/HUMANO `Gr00tN1d7` checkpoints and exports them for starVLA's regular loader, trainer and policy server. The original checkpoint is not needed afterward. Commands below run from the starVLA root in its Python environment.

```bash
python -m examples.simBenchmarks.HUMANO.convert_checkpoint \
  --source /path/to/original/gr00t \
  --output "$CHECKPOINT_ROOT/basic/gr00t-starvla" \
  --backbone-path /path/to/Cosmos-Reason2-2B \
  --export-backbone-path nvidia/Cosmos-Reason2-2B \
  --backbone-revision 9ce19a195e423419c349abfc86fd07178b230561 \
  --data-mix humano_basic
```

Select the data mixture corresponding to the source model. Convert only the selected checkpoint; there is no batch/full-pretrain conversion step in this workflow. Conversion creates:

```text
config.yaml
dataset_statistics.json
conversion.json
final_model/pytorch_model.pt
```

`config.yaml` selects `framework.name: CosmosGR00T` and contains the complete backbone and action-head capabilities, modality dimensions, embodiment settings and data transforms derived from the source checkpoint. Model loading reads this configuration directly. The Cosmos configuration/tokenizer/image processor remains a base-model dependency; use a local directory or Hugging Face repository in `framework.qwenvl.base_vlm`. Base Cosmos weights are not loaded.

After mapping the module prefixes, all tensor shapes, dtypes and values must match. The converter preserves uniform BF16 or FP32 storage and rejects mixed/unsupported precision instead of silently casting weights. Conversion maps native `backbone.*` keys to `qwen_vl_interface.*` and `action_head.*` keys to `action_model.*`; names within each module remain unchanged. The converter rejects incomplete/incompatible checkpoints instead of silently initializing missing tensors. The converter uses PyTorch `.pt` serialization, which preserves shared tensor storage and all parameter keys. Training uses starVLA's existing `.pt` save path and ordinary state-dictionary loading; no trainer changes are required for shared parameters.

### Load, serve and train

```python
from starVLA.model.framework.base_framework import baseframework

model = baseframework.from_pretrained(
    "checkpoints/HUMANO-models/basic/gr00t-starvla/final_model/pytorch_model.pt",
    config_overrides=["framework.qwenvl.base_vlm=/path/to/Cosmos-Reason2-2B"],
).to("cuda").eval()
```

The HUMANO `serve_policy` adapter accepts the standard weight file or its converted run directory. It normalizes observations with the saved data transforms and calls `PolicyServerWrapper` with `use_bf16=True`; the standard wrapper decodes model outputs through `PolicyNormProcessor`. Convert original NVIDIA checkpoint directories before loading or training.

```bash
bash examples/simBenchmarks/HUMANO/train_files/gr00t/train_starvla.sh \
  "$CHECKPOINT_ROOT/basic/gr00t-starvla/final_model/pytorch_model.pt" \
  /path/to/HUMANO/data 20000 \
  --datasets.vla_data.data_mix humano_basic \
  --run_id cosmos_gr00t_basic_finetune
```

The launcher reads the exported run configuration and passes the weights through `trainer.pretrained_checkpoint`. Its positional step count and data root are required. The launcher accepts `.pt` and `.safetensors` inputs with a matching CosmosGR00T configuration and saves subsequent checkpoints as `.pt`. Retain `config.yaml` and `dataset_statistics.json` for model loading, and `config.full.yaml` for continuing a training run. The launcher prefers the full training configuration when available. Configuration snapshots follow starVLA's existing behavior: initial full/accessed configurations and accessed-configuration updates at periodic checkpoints.

Continuing from these weights starts a fresh optimizer. The current starVLA weight checkpoints do not contain optimizer moments and RNG/data-loader state; this is not exact interrupted-training recovery. The NVIDIA optimizer state is not converted.

### Module debugging

To debug the head alone, use `python -m starVLA.model.modules.action_model.GR00T_ActionHeader --config_yaml <converted-run>/config.yaml --device cuda`. This runs synthetic forward/backward and inference without constructing a VLM.
