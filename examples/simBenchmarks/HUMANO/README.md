# HUMANO Training and Evaluation

For λ₀ training and evaluation, see the [OpenLambda guide](../../modelExtensions/OpenLambda/README.md). The instructions below cover GR00T.

[Technical report](https://arxiv.org/abs/2611.41337) | [Project website](https://symbiosis-robotics.github.io/HUMANO/) | [Checkpoints](https://huggingface.co/Symbiosis-Robotics/HUMANO-models)

This example integrates [HUMANO](https://github.com/Symbiosis-Robotics/HUMANO) with starVLA for suite-level training and parallel ID/OOD evaluation. It includes the GR00T N1.7 baseline and public checkpoints for all 8 suites.

## 0. Environment Setup

Use separate environments for the policy and simulator:

- **starVLA** runs model training and inference.
- **HUMANO** runs simulation and computes task metrics.

Follow the [training and evaluation guide](train_files/gr00t/README.md#0-environment-setup) to install both environments, configure HUMANO resources and prepare data and checkpoints. HUMANO maintains the [simulator installation instructions](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/install.md) and [simulation resource guide](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/data/resources.md).

## 1. Training

Train on a selected suite or jointly on all 8 suites with the native starVLA trainer. Set `datasets.vla_data.data_mix` to `humano_<suite>`, or `humano_all` for the full dataset. See [Training](train_files/gr00t/README.md#3-training) for commands and initialization settings.

## 2. Parallel Evaluation

Use the [parallel suite workflow](train_files/gr00t/README.md#4-evaluation):

- Set `SUITE` to select the task manifest and matching checkpoint.
- Set `CONDITION=id` or `ood/<dimension>` to select the evaluation data.
- Set `GPU_IDS` as the process-to-GPU mapping: `0,1` runs two groups on two GPUs, `0,0` runs two groups on one GPU, and `0,0,1,1` runs four groups on two GPUs. Each entry represents one policy/simulator group, so repeated GPU IDs are supported.

The guide includes all-suite loops, 7 OOD conditions, task-specific time budgets and result aggregation. Keep each suite's checkpoint fixed across ID/OOD.

## 3. Data Interface

| Field | GR00T input/output order |
| --- | --- |
| Image and instruction | Current ego RGB frame and task instruction |
| State, 1 × 46 | Left leg, right leg, waist, left arm, right arm, left hand, right hand, projected gravity |
| Actions, 40 × 78 | 64 SONIC token values, 7 left-hand targets, 7 right-hand targets |

The HUMANO adapter normalizes states and training action labels with the checkpoint-defined data transforms. The policy adapter uses the same transforms for observations and action decoding; CosmosGR00T operates on normalized states/actions and processes images through its existing Cosmos interface. See HUMANO's [evaluation protocol](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/benchmark/evaluation.md) for task metrics and execution settings.

## 4. GR00T N1.7 Integration

HUMANO's GR00T N1.7 checkpoints use starVLA's existing `CosmosGR00T`, shared action head and CosmosReason2 backbone. The converter maps native weights into these modules and records their required capabilities in the standard configuration. See [GR00T N1.7 Integration](train_files/gr00t/README.md#5-gr00t-n17-integration) for the capability settings, native-checkpoint comparison and conversion script.

## 5. Benchmark Results and Checkpoints

GR00T N1.7 is trained separately on each HUMANO suite under the Per-Suite protocol. The resulting checkpoint is used for both ID and OOD evaluation on that suite. The following results are taken from the [HUMANO project leaderboard](https://symbiosis-robotics.github.io/HUMANO/benchmark.html?protocol=per-suite#leaderboard) and expressed as success rates (%).

### In-distribution Evaluation

The table summarizes ID performance across the 8 HUMANO suites and links the starVLA checkpoints used for both ID and OOD evaluation.

| Suite | ID success (%) | starVLA checkpoint (ID / OOD) |
| --- | ---: | --- |
| Basic | 21.6 | [basic/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/basic/gr00t-starvla) |
| Advanced | 34.0 | [advanced/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/advanced/gr00t-starvla) |
| Spatial | 35.8 | [spatial/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/spatial/gr00t-starvla) |
| Object | 41.6 | [object/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/object/gr00t-starvla) |
| Movement | 36.4 | [movement/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/movement/gr00t-starvla) |
| Goal | 19.2 | [goal/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/goal/gr00t-starvla) |
| Long | 14.6 | [long/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/long/gr00t-starvla) |
| Conditional (`condition`) | 24.8 | [condition/gr00t-starvla](https://huggingface.co/Symbiosis-Robotics/HUMANO-models/tree/main/condition/gr00t-starvla) |

The mean ID success rate is **27.8% across 100 tasks** and **28.5% when the 8 suites are weighted equally**.

### Out-of-distribution Evaluation

OOD evaluation reuses the 8 suite checkpoints linked above, with each task evaluated using its corresponding suite checkpoint. The following results from the [HUMANO-Plus leaderboard](https://symbiosis-robotics.github.io/HUMANO/benchmark.html?protocol=per-suite&split=ood#leaderboard) cover 7 distribution shifts, with each score averaged over 100 tasks.

| Distribution shift | OOD success (%) |
| --- | ---: |
| Distractor | 27.8 |
| Lighting | 26.3 |
| Background | 31.6 |
| Camera | 1.2 |
| Language | 23.8 |
| Sensor | 2.3 |
| Robot Init. | 22.2 |
| **Average** | **19.3** |
