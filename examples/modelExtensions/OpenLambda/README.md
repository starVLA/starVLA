# OpenLambda / λ₀

Use the starVLA trainer with the upstream λ₀ model, data processing and action
sampler for [SIMPLE](../../simBenchmarks/SIMPLE/README.md) and
[HUMANO](../../simBenchmarks/HUMANO/README.md) simulation.

## Benchmark results

Success rate (%) ↑, as reported by upstream OpenLambda:

| Benchmark | Tasks | Training / evaluation setting | π₀.₅ (OpenPI)<br>3+B | GR00T N1.7<br>~3B | λ₀<br>~2.2B |
| --- | ---: | --- | ---: | ---: | ---: |
| [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE#-simulation-benchmarking-results) | 6 | Core tasks, Levels 0–2 | 51.1 | — | **90.0** |
| [HUMANO](https://symbiosis-robotics.github.io/HUMANO/benchmark.html) | 100 | Joint training, ID | — | 19.5 | **38.1** |
| HUMANO-Plus | 100 | Joint training, OOD | — | 14.1 | **22.6** |

“—” indicates a result not listed in the upstream comparison.

Source: [OpenLambda simulation benchmarks](https://github.com/LambdaHumanoid/openlambda/blob/fc4afcf83a88c78ccb9ec96a010e63a1ccdeeeeb/README.md#simulation-benchmarks).
These are upstream results, not benchmark runs of this starVLA integration.

## Setup

Run commands from the starVLA root. Keep model and simulator environments separate;
use these optional requirements instead of starVLA's root `requirements.txt`.

```bash
uv venv --python 3.11 .venv-lambda0
uv pip install --python .venv-lambda0/bin/python \
  -r examples/modelExtensions/OpenLambda/requirements-train.txt -e .
export LAMBDA0_PYTHON="$PWD/.venv-lambda0/bin/python"
```

For inference only, use `requirements-policy.txt`. Install the simulator and its
assets using the corresponding benchmark guide. SIMPLE also requires an
OpenLambda checkout at the pinned revision for its simulator adapters; see the
[SIMPLE setup](../../simBenchmarks/SIMPLE/README.md).

## Released weights

| Upstream release | Local checkpoint directory | Usage |
| --- | --- | --- |
| [Midtrain 100k](https://huggingface.co/lambda-humanoid/lambda0-midtrain-100k) | Download root | Stage III initialization; no benchmark normalization bundle. SIMPLE head included; HUMANO head requires initialization below. |
| [SIMPLE](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints) | `<download>/<task>/` | Six task policies; use the matching task's stats, action space 3 and embodiment 7. |
| [HUMANO joint 100k](https://huggingface.co/lambda-humanoid/lambda0-humano100-100k) | Download root | Joint 100-task policy; dataset metadata supplies embodiment 5. |
| [HUMANO per-suite](https://huggingface.co/lambda-humanoid/lambda0-humano-checkpoints) | `<download>/<suite>/` | Eight suite policies; supply `--embodiment-id 5` or export `LAMBDA0_EMBODIMENT_ID=5`. |

Download the complete checkpoint directory, including processor and `data_bundle`,
not only `model.safetensors`. For example, in the model environment:

```bash
hf download lambda-humanoid/lambda0-midtrain-100k --local-dir /absolute/path/midtrain
hf download lambda-humanoid/lambda0-simple-checkpoints --include 'bend_pick/*' --local-dir /absolute/path/simple
hf download lambda-humanoid/lambda0-humano100-100k --local-dir /absolute/path/humano-joint
hf download lambda-humanoid/lambda0-humano-checkpoints --include 'basic/*' --local-dir /absolute/path/humano-suites
```

Pass a **local directory**, such as `/absolute/path/simple/bend_pick`, to the
supplied entrypoints; they do not resolve Hugging Face repository IDs. SIMPLE and
per-suite HUMANO releases contain inference statistics but omit `data_bundle/train/`;
prepare training metadata separately before fine-tuning. Keep the released stats
for evaluation of released weights.

## Training

Initialize from a native λ₀ checkpoint supporting the target action space and
embodiment. Training requires a prepared bundle with metadata and normalization
statistics. To initialize HUMANO from midtrain, first use the upstream loader to
add its missing action head, then point `LAMBDA0_CHECKPOINT` at the new directory:

```python
import torch
from lambda0.models import Lambda0, Lambda0Processor

torch.manual_seed(42)
source = "/absolute/path/midtrain"
output = "/absolute/path/new-humano-initialization"
model = Lambda0.from_pretrained_or_vlm(source, dtype=torch.float32)
model.save_pretrained(output)
Lambda0Processor.from_pretrained(source).save_pretrained(output)
```

The added head is newly initialized and must be trained; this is not a HUMANO
evaluation checkpoint. The starVLA loader otherwise preserves the checkpoint's
architecture and rejects missing target heads. This initialization follows upstream
head expansion; the example training hyperparameters are not an exact reproduction
of every upstream Stage III recipe.

For HUMANO data preparation:

```bash
"$LAMBDA0_PYTHON" -m examples.modelExtensions.OpenLambda.prepare_humano \
  --data-root /absolute/path/HUMANO/data \
  --dataset train/basic/G1WholebodyGroundBoxPickTeleop \
  --embodiment-id 5 --output /absolute/path/new-humano-bundle
```

Repeat `--dataset` for more tasks. Use `--normalization-group NAME` to explicitly
share training statistics. Preserve the checkpoint's existing bundle when using
released weights. SIMPLE preparation follows upstream `lambda0 prepare` and
`configs/lambda0/posttrain/simple_core6/`.

```bash
export LAMBDA0_CHECKPOINT=/absolute/path/native-lambda0-checkpoint
export LAMBDA0_BUNDLE=/absolute/path/prepared-humano-bundle
export HUMANO_DATA_ROOT=/absolute/path/HUMANO/data
export WANDB_MODE=disabled
bash examples/simBenchmarks/HUMANO/train_files/lambda0/train.sh \
  --run_id lambda0_humano_run1 --trainer.max_train_steps 1000
```

For SIMPLE, use its [training recipe](../../simBenchmarks/SIMPLE/README.md).
These recipes use one process and one action space, with RTC and EMA disabled.
Start each run in a new output directory. Configured state/action dimensions and
horizon must match the selected bundle and checkpoint; mismatches are rejected.
Select tasks with `dataset_names`; `data_mix` is the trainer log label.

## Checkpoints

Keep `lambda0_assets/` alongside the run's `checkpoints/` and `final_model/`
directories. HUMANO accepts native checkpoint directories or starVLA weight files
with these assets. Export starVLA weights before serving them with upstream SIMPLE:

```bash
"$LAMBDA0_PYTHON" -m examples.modelExtensions.OpenLambda.lambda0_checkpoint \
  --checkpoint results/Checkpoints/lambda0_humano_run1/final_model/pytorch_model.pt \
  --output /absolute/path/new-lambda0-export
```

The export directory must be new. Export includes model weights, processor and
normalization assets; it does not convert optimizer state or EMA. Load these weights
with `Lambda0Policy` or the supplied server, not the generic
`baseframework.from_pretrained` / `PolicyServerWrapper` path.

## HUMANO evaluation

Select a dataset key from the checkpoint's `data_bundle/manifest.json`:

```bash
export HUMANO_ROOT=/absolute/path/HUMANO
export LAMBDA0_CHECKPOINT=/absolute/path/lambda0-humano-checkpoint
export LAMBDA0_DATASET=humano_basic__G1WholebodyGroundBoxPickTeleop
export PYTHONPATH="$PWD:$HUMANO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export EVAL_ROOT=/absolute/path/new-evaluations
export GPU_IDS=0 NUM_EPISODES=25 SEED=42
bash examples/simBenchmarks/HUMANO/eval_files/evaluate_lambda0_suite.sh basic id
# Same checkpoint for OOD:
bash examples/simBenchmarks/HUMANO/eval_files/evaluate_lambda0_suite.sh basic ood/camera
```

The launcher starts policy services and uses `$HUMANO_ROOT/.venv/bin/python` for
simulation; override it with `HUMANO_PYTHON`. Tasks sharing a service must share
normalization and embodiment; the launcher validates this. Use fresh output paths.

To start a policy service separately:

```bash
"$LAMBDA0_PYTHON" -m examples.simBenchmarks.HUMANO.eval_files.serve_lambda0 \
  --checkpoint "$LAMBDA0_CHECKPOINT" --dataset "$LAMBDA0_DATASET" \
  --device cuda:0 --host 127.0.0.1 --port 10093
```

HUMANO uses 46D states and 78D actions, returning the first 40 of 50 generated
frames. For SIMPLE server and evaluator commands, see its
[guide](../../simBenchmarks/SIMPLE/README.md).

## Validation

Run the committed CPU regression tests from the starVLA root:

```bash
uv pip install --python "$LAMBDA0_PYTHON" pytest
STARVLA_DISABLE_DEEPSPEED=1 NO_ALBUMENTATIONS_UPDATE=1 \
  "$LAMBDA0_PYTHON" -m pytest examples/modelExtensions/OpenLambda/test_lambda0.py -q
```

Tests use small upstream models and a deterministic processor fixture without
downloading weights. They cover both trainer recipes, loss/gradient equivalence,
checkpoint export, normalization, precision, seed/reset and optional module loading.

Existing real-checkpoint results are recorded in [validation.json](validation.json)
with their original upstream revision. The SIMPLE protocol update has a separate
regression record; it does not relabel those earlier runs as new measurements:

| Integration check | Result |
| --- | --- |
| SIMPLE bend_pick / xmove_pick, 4 observations | Upstream input/action maximum difference **0** |
| HUMANO joint / basic suite, 8 observations | Upstream input/action maximum difference **0** |
| Real SIMPLE and HUMANO joint save/export/reload | Action maximum difference **0** |
| SIMPLE, HUMANO joint/basic HTTP services | Passed |
| AMO / SONIC short MuJoCo playback | 100 / 50 physics steps; no engine warnings |

The success rates in [Benchmark results](#benchmark-results) are upstream
measurements. These local checks establish compatibility on the tested cases;
they do not measure complete-episode success rates.

## Scope and maintenance

Local checks cover small-model training, checkpoint round trips, released-model
input/output parity, HTTP serving and short MuJoCo playback. Full training,
multi-GPU execution and complete Isaac benchmark evaluations remain unvalidated.
Midtrain loading and the HUMANO head-initialization recipe are verified; other
task/suite releases have configuration checks only. Download/debug scripts and raw
validation assets remain outside this repository.

Upstream source versions are recorded in
[`lambda0_upstreams.json`](../../../starVLA/model/lambda0_upstreams.json).
When updating openlambda, update the requirement pin and source record together,
then rerun training, checkpoint and inference compatibility checks.
