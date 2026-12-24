# StarRUA: A Minimal, Scalable SFT Baseline for Open-Source Robot-Use Agents

StarRUA extends StarVLA with supervised fine-tuning (SFT) for multi-turn robot control. Given a task, current camera views and feedback from earlier actions, a vision-language model learns to explain its next move and generate a command the robot can execute.

> [!IMPORTANT]
> To keep the codebase clean and focused, ongoing pure-RUA training and evaluation are now maintained in the standalone repository: **[rua-index/starRUA](https://github.com/rua-index/starRUA)**.

<a name="training-and-evaluation-workflow"></a>

## 1. From Toy Quick Start to RUA Scaling

<p align="center">
  <img src="assets/starrua-workflow.gif" alt="StarRUA Overview: Teach an open-source VLM to control a robot arm, toy LIBERO quick start in 5 GPU-hours, multi-axis evaluation &amp; 5-way zero-shot extrapolation, and RUA data scaling from 4.1K to 113.7K+ trajectories.">
</p>

Click any step below to inspect its standalone animation (the overview above auto-plays all four sequentially):

<details>
<summary><strong>01 · Teach an Open VLM</strong> — closed-loop visual control with multi-turn trajectory SFT, without adding a custom action head</summary>
<p align="center"><img src="assets/starrua-01-overview.gif" alt="Step 01: Multi-turn SFT teaches an open VLM to control a robot arm."></p>
</details>

<details>
<summary><strong>02 · Toy Quick Start (Train)</strong> — compact 3-suite LIBERO (<code>4,147</code> trajectories) trained in <strong>2 GPUs × 2h 40m (≈ 5 GPU-h)</strong> with <code>Accelerate DDP</code> (<code>2.38×</code> faster), or up to <code>152K</code> tokens / <code>66</code> frames with <code>verl FSDP2 + SP2</code></summary>
<p align="center"><img src="assets/starrua-02-quickstart.gif" alt="Step 02: Compact LIBERO toy set trains a baseline agent in 5 GPU-hours."></p>
</details>

<details>
<summary><strong>03 · Multi-Axis Eval &amp; Model Scaling</strong> — in-domain control (<code>56%–97%</code>), <strong>5-way zero-shot OOD extrapolation</strong> (<code>LIBERO-Long/Plus/Pro</code>, <code>VLA-Arena</code>, <code>RoboLab-120</code>), and general VLM QA retention across <code>0.8B–35B</code></summary>
<p align="center"><img src="assets/starrua-03-eval.gif" alt="Step 03: Multi-axis evaluation across in-domain suites, 5 OOD benchmarks, and general VLM QA."></p>
</details>

<details>
<summary><strong>04 · Scale Diverse RUA Data</strong> — keep the SFT loop fixed and mix diverse RUA datasets (<code>4.1K → 55.8K → 61.7K → 113.7K+</code> across <code>ShareRUA</code>, <code>RoboCasa365</code>, <code>CaPtain</code>, <code>EmbodiedBench</code>, <code>Guava</code>, <code>YAM</code>, or your own rollouts)</summary>
<p align="center"><img src="assets/starrua-04-scaling.gif" alt="Step 04: The same SFT recipe scales from 4.1K to 113.7K+ RUA trajectories."></p>
</details>

<a name="2-quick-start-trajectory-sft-on-libero"></a>

## 2. Quick start

<a name="sft-dataset"></a>

### Supervised fine-tuning dataset

This quick start uses LIBERO trajectories from [`shareRUA/starrua-libero-4k`](https://huggingface.co/datasets/shareRUA/starrua-libero-4k) to illustrate SFT. Each sample covers one interaction from the task instruction to the final action. Each turn pairs two camera views and the robot state with the recorded rationale and arm and gripper command. Both models train on the same three LIBERO suites. The fourth suite, LIBERO-Long, tests whether the policy can use these skills on held-out tasks.

| Training suite | Tasks | Trajectories | Share of trajectories | Action turns | Camera images |
| --- | ---: | ---: | ---: | ---: | ---: |
| Goal | 10 | 1,091 | 26.3% | 10,547 | 21,094 |
| Spatial | 10 | 1,602 | 38.6% | 16,165 | 32,330 |
| Object | 10 | 1,454 | 35.1% | 14,845 | 29,690 |
| **Total** | **30** | **4,147** | **100%** | **41,557** | **83,114** |

<a name="standard-libero-results"></a>

### LIBERO and general capability results

Base denotes the model before trajectory SFT. Numbered epochs show checkpoints trained on the trajectories above. Robot scores report success on completed trials, and question-answering scores report accuracy.

<table>
  <thead>
    <tr>
      <th rowspan="2" scope="col">Model</th>
      <th rowspan="2" scope="col" align="center"><div align="center">Epoch</div></th>
      <th rowspan="2" scope="col" align="center"><div align="center">Global batch size</div></th>
      <th rowspan="2" scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)" align="center"><div align="center">GPUs × training time</div></th>
      <th colspan="3" scope="colgroup" align="center"><div align="center">LIBERO training suites</div></th>
      <th colspan="5" scope="colgroup" align="center" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><div align="center">Robot generalization</div></th>
      <th colspan="4" scope="colgroup" align="center"><div align="center">General capabilities</div></th>
    </tr>
    <tr>
      <th scope="col">Goal</th><th scope="col">Spatial</th><th scope="col">Object</th>
      <th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Long</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Plus</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Pro</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">VLA-Arena</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">RoboLab-120</th>
      <th scope="col">GSM8K</th><th scope="col">MMLU-Pro</th><th scope="col">RealWorldQA</th><th scope="col">ERQA</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Qwen3.5-9B</strong></td><td align="center"><div align="center"><strong>Base</strong></div></td><td align="center"><div align="center"><strong>N/A</strong></div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>N/A</strong></td>
      <td><strong>1%</strong></td><td><strong>0%</strong></td><td><strong>0%</strong></td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td>
      <td><strong>94.31%</strong></td><td><strong>72.40%</strong></td><td><strong>71.63%</strong></td><td><strong>43.75%</strong></td>
    </tr>
    <tr>
      <td>Qwen3.5-9B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 2 h 40 min ≈ 5 GPU-h</td>
      <td>56%</td><td>76%</td><td>76%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">12%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">39%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2%</td>
      <td>95.83%</td><td>72.64%</td><td>64.31%</td><td>28.00%</td>
    </tr>
    <tr>
      <td><strong>Qwen4-35B-A3B</strong></td><td align="center"><div align="center"><strong>Base</strong></div></td><td align="center"><div align="center"><strong>N/A</strong></div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>N/A</strong></td>
      <td><strong>2%</strong></td><td><strong>0%</strong></td><td><strong>1%</strong></td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>1%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>4%</strong></td>
      <td><strong>97.04%</strong></td><td><strong>83.09%</strong></td><td><strong>81.96%</strong></td><td><strong>65.25%</strong></td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 7 h 44 min ≈ 62 GPU-h</td>
      <td>68%</td><td>81%</td><td>92%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">49%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">64%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">29%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">17%</td>
      <td>96.89%</td><td>82.72%</td><td>77.65%</td><td>50.75%</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">2</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 15 h 19 min ≈ 123 GPU-h</td>
      <td>62%</td><td>87%</td><td>97%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">46%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">54%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">56%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">22%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">17%</td>
      <td>97.04%</td><td>82.98%</td><td>79.48%</td><td>53.50%</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">3</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 22 h 53 min ≈ 183 GPU-h</td>
      <td>66%</td><td>84%</td><td>96%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">43%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">57%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">18%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td>
      <td>96.82%</td><td>83.23%</td><td>79.74%</td><td>56.25%</td>
    </tr>
    <tr>
      <td colspan="16"><hr /></td>
    </tr>
    <tr>
      <td>Qwen3.5-0.8B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 1 h 44 min ≈ 3.5 GPU-h</td>
      <td>39%</td><td>55%</td><td>64%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">0%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">32%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">44%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">4%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">1%</td>
      <td>1.21%</td><td>16.59%</td><td>37.25%</td><td>9.75%</td>
    </tr>
    <tr>
      <td>Qwen3.5-4B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 2 h 14 min ≈ 4.5 GPU-h</td>
      <td>66%</td><td>83%</td><td>87%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">13%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">43%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">44%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">4%</td>
      <td>91.21%</td><td>63.17%</td><td>53.59%</td><td>19.00%</td>
    </tr>
  </tbody>
</table>

**Model scaling in RUA.** Comparing checkpoints across backbone sizes (`Qwen3.5-0.8B` → `4B` → `9B` → `Qwen4-35B-A3B`) demonstrates clear model-scaling behavior: larger VLM backbones substantially improve zero-shot robot generalization (`LIBERO-Long` `0% → 49%`, `VLA-Arena` `4% → 29%`, `RoboLab-120` `1% → 17%`) while preserving general reasoning and visual QA capabilities.

## 3. Train on your own rollouts

Start with trajectories from your robot and choose evaluation tasks that reflect what you want the policy to do. The commands below illustrate the workflow with LIBERO.

<details>
<summary><strong>1. Collect SFT data</strong></summary>

Export each demonstration or policy interaction as one chronological JSONL record. Use the action format accepted by your deployment controller. User turns carry camera views, robot state and execution feedback. Assistant turns record the next action and any available reasoning.

> #### Rollout format

Write one JSON object per line. This shortened LIBERO record is expanded for readability. Each observation has two camera views and each assistant turn contains the complete arm and gripper command.

```json
{
  "uid": "ketchup-001",
  "messages": [
    {"role": "system", "content": "Pick up the ketchup and place it in the basket."},
    {"role": "user", "content": [
      {"type": "text", "text": "The gripper is open."},
      {"type": "image", "image": "frames/agent-000.jpg"},
      {"type": "image", "image": "frames/wrist-000.jpg"}
    ]},
    {"role": "assistant", "content": "<think>Move toward the bottle.</think>\n{\"arm\":{\"x\":0,\"y\":-15,\"z\":0,\"roll\":0,\"pitch\":0,\"yaw\":0},\"gripper\":{\"width\":0}}"},
    {"role": "user", "content": [
      {"type": "text", "text": "The arm reached its target. The bottle is still to the left."},
      {"type": "image", "image": "frames/agent-001.jpg"},
      {"type": "image", "image": "frames/wrist-001.jpg"}
    ]},
    {"role": "assistant", "content": "{\"arm\":{\"x\":1,\"y\":-10,\"z\":0,\"roll\":0,\"pitch\":0,\"yaw\":0},\"gripper\":{\"width\":0}}"}
  ]
}
```

The dataset accepts `system`, `user` and `assistant` messages. Put images, robot state and execution feedback in the corresponding user turn. The processor reads images in message order. Relative image paths resolve against the JSONL file's directory, and absolute paths also work. For LIBERO, put the agent view before the wrist view and use the full arm and gripper command.

By default, all assistant replies and their end-of-message tokens are supervised. Add `"supervise": [4]` at the record level to select only the final reply in this example. The indices are zero-based within `messages`. Earlier turns, including recorded reasoning, remain available as context. If a rollout exceeds the configured length, the loader reports its UID. [Dataset and collator](../starVLA/dataloader/agentic_dataset/agentic_rollout.py)

<a name="train-from-a-larger-frozen-index"></a>

For repeated runs, a frozen index can reference token IDs and supervision masks cached for the model's processor, along with the corresponding images. [Cached input and frozen indexes](train_files/SEQUENCE_PARALLEL.md#reuse-a-frozen-holdout-index) · [Qwen4 data preparation](train_files/qwen4/README.md#data-and-schedule)

> #### Rollout dataset sources

Browse public robot datasets in the [ShareRUA dataset collection](https://huggingface.co/collections/shareRUA/opensource-data). Larger StarRUA datasets are planned for release on Hugging Face.

<details open>
<summary>Dataset sizes and sources used in earlier runs</summary>

| Dataset | Distinct training examples | Contents |
| --- | ---: | --- |
| Compact LIBERO | 4,147 complete rollouts | 30 Goal, Spatial and Object tasks, with 41,557 assistant turns and 83,114 images. [Source dataset](https://huggingface.co/datasets/shareRUA/starrua-libero-4k) |
| Expanded LIBERO | 55,857 trajectory records | Successful LIBERO trajectories from a broader collection. |
| Multi-source embodied mix | 61,726 records | Expanded LIBERO plus 5,869 windows from CaPtain (5,129), EmbodiedBench (624), Guava (72) and YAM (44). |
| ShareRUA LIBERO subset | 6,133 complete rollouts | Successful Goal, Spatial, Object and LIBERO-90 rollouts. [Source dataset](https://huggingface.co/datasets/shareRUA/libero-pear-10k-trajectories) |
| RoboCasa365 demonstrations | 16,371 action events | 876 demonstrations with three camera views and State16 as input, and an explanation and Action12 as the target. |
| Larger multi-source mix | 113,696 samples | Combines the 61,726-record mix, 35,599 filtered ShareRUA records and 16,371 RoboCasa365 action events. Padding fills the index to 113,728 rows. |

[LIBERO evaluation results](eval_files/robot_tasks/README.md#recorded-libero-results) · [Frozen-index preparation](train_files/SEQUENCE_PARALLEL.md#reuse-a-frozen-holdout-index)

</details>

</details>

<details>
<summary><strong>2. Train with SFT</strong></summary>

Use the task, observations and earlier turns as context. Apply the training loss to the selected assistant replies, including the reasoning and structured action in those replies.

> #### Train with Accelerate and Qwen3.5-9B

From the StarVLA root, set the model path and point `ROLLOUT_JSONL` to a file with at least two complete rollouts. This single-GPU example uses a LIBERO export. Tested with PyTorch 2.14.0, Transformers 5.22.2 and Accelerate 1.15.0.

```bash
export STARVLM_MODEL="$PWD/models/Qwen3.5-9B"
export ROLLOUT_JSONL="$PWD/data/libero/rollouts.jsonl"

mkdir -p playground/Checkpoints
run_dir=$(mktemp -d "$PWD/playground/Checkpoints/starrua-libero-XXXXXXXX")
WANDB_MODE=disabled torchrun --standalone --nproc-per-node=1 \
  --module starVLA.training.train_starRUA \
  --config_yaml starRUA/train_files/config/qwen35.yaml --run_root_dir "$run_dir"
```

The default runs one BF16 update over two rollouts with activation checkpointing and exports the model and processor to `$run_dir/agentic_rollout_sft/final_model/`. Set `--trainer.max_train_steps` for a longer run. For FP32 weights and optimizer state, add `--framework.qwenvl.load_dtype float32` and allow enough memory for a full model replica per GPU. [Training configuration](train_files/config/qwen35.yaml)

<a name="how-the-accelerate-update-weights-long-and-short-rollouts"></a>

Each supervised next token has equal weight in an Accelerate update. The loss is normalized by the total number of supervised tokens across all GPUs and gradient accumulation steps. [SFT update](../starVLA/training/train_starRUA.py)

Use the exported policy in the evaluation step below. For multi-GPU recipes and their memory and throughput measurements, see [Training efficiency](#4-training-efficiency).

</details>

<details>
<summary><strong>3. Evaluate the trained policy</strong></summary>

<a name="evaluation"></a>
<a name="5-evaluation"></a>

> #### Evaluation approach

Define what counts as success for your task, then run the policy in closed loop so each action affects what it observes next. Measure success on familiar tasks and repeat the evaluation on held-out tasks or under changes you expect at deployment. Compare the base model and the fine-tuned policy on the same language and vision questions to see how robot training affects their other capabilities.

> #### Evaluation in the LIBERO quick start

The quick start compares the base model with checkpoints from successive SFT epochs. For robot tasks, it reports successful trials divided by completed trials. [LIBERO and general capability results](#standard-libero-results)

- **Training suites.** LIBERO Goal, Spatial and Object measure success on the three suites used for SFT.
- **Robot generalization.** LIBERO-Long covers held-out tasks. LIBERO-Plus and LIBERO-Pro introduce perturbations, while VLA-Arena and RoboLab evaluate the policy on additional robot tasks. [Robot task evaluation](eval_files/robot_tasks/README.md)
- **General capabilities.** GSM8K measures mathematical reasoning, and MMLU-Pro tests knowledge and reasoning across subjects. RealWorldQA and ERQA measure visual and embodied reasoning. [General capabilities evaluation](eval_files/general_capabilities/README.md)

> #### Inspect one LIBERO action

To inspect one decision, run the following command from the repository root after the single-GPU example above. It uses the exported checkpoint, executes one action in LIBERO and writes the model response and parsed command to `$run_dir/libero-smoke/episodes.jsonl`. [Simulator and renderer setup](eval_files/robot_tasks/README.md#evaluate-a-starrua-checkpoint-on-libero)

```bash
MODEL="$run_dir/agentic_rollout_sft/final_model" RUN="$run_dir/libero-smoke" \
  bash starRUA/eval_files/robot_tasks/eval_robot_tasks.sh libero \
  --suite libero_goal --task-ids 0 --trial-ids 0 --max-turns 1 --sample --seed 7
```

</details>

## 4. Training efficiency

### Training backends

StarRUA uses the same training entry point for these recipes. The YAML selects the training loop through its `backend` field. [Training entry point](../starVLA/training/train_starRUA.py)

| Recipe | How the GPUs are used | Measurements |
| --- | --- | --- |
| [`backend: accelerate`](train_files/config/qwen35.yaml) | Each GPU holds a model replica and processes its own rollouts. Gradient accumulation increases the effective batch. | [DDP and verl on the same 512 trajectories](train_files/THROUGHPUT.md#throughput-on-the-same-512-trajectories) |
| [`backend: verl`](../starVLA/config/training/starrua_sequence_parallel.yaml) | FSDP2 shards model state. With Ulysses enabled, a group of GPUs also shares each input sequence. | [Sequence length and memory limits](train_files/THROUGHPUT.md#what-fits-when-trajectories-approach-the-length-limit) |
| [`backend: qwen4_fsdp2`](train_files/config/qwen4.yaml) | The [native FSDP2](train_files/config/qwen4.yaml) and [verl FSDP2](train_files/config/qwen4_verl.yaml) recipes handle the large N-gram embedding and CPU offload differently. | [Eight-GPU MoE comparison](train_files/THROUGHPUT.md#scaling-to-a-moe-backbone) |

### Two-GPU throughput on LIBERO rollouts

Accelerate DDP and verl FSDP2 with Ulysses SP2 fine-tuned Qwen3.5-9B on the same two H200 GPUs. Each ran eight updates with a global batch of two. After four warm-up updates, each processed the same eight rollouts once. They ranged from 7,286 to 10,002 input tokens and totaled 68,855 input tokens and 37,454 supervised tokens.

| Recipe | Seconds/update | Input tokens/s | Supervised tokens/s | Peak per GPU (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Accelerate DDP | 2.12 | 8,124 | 4,419 | 121.9 |
| verl FSDP2 + Ulysses SP2 | 5.04 | 3,419 | 1,860 | 93.5 |

DDP kept a full model on each GPU and processed one rollout per GPU. The verl recipe sharded model state and used both GPUs to process each sequence, with optimizer and activation offload enabled. On these rollouts, DDP delivered 2.38× the input throughput and the verl recipe used 28.4 GiB less peak memory per GPU. Throughput is summed across both GPUs. Peak memory is the highest device reading sampled once per second during each run.

<a name="run-accelerate-on-two-gpus"></a>

<details>
<summary>Run Accelerate on two GPUs</summary>

For a two-update training example, set `STARVLM_MODEL` and `ROLLOUT_JSONL` as in the [training step](#train-with-accelerate-and-qwen35-9b) and use eight rollouts. Each GPU processes one trajectory per microbatch. Two accumulation steps give a global batch of four. The throughput table above used a global batch of two.

```bash
mkdir -p playground/Checkpoints
run_dir=$(mktemp -d playground/Checkpoints/starrua-XXXXXXXX)
CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=disabled torchrun --standalone --nproc-per-node=2 \
  --module starVLA.training.train_starRUA \
  --config_yaml starRUA/train_files/config/qwen35.yaml \
  --trainer.max_train_steps 2 --run_root_dir "$run_dir"
```

The model and processor are exported to `$run_dir/agentic_rollout_sft/final_model/`.

</details>

<a name="eight-gpu-throughput-and-batch-limits"></a>

### Eight-GPU throughput

On eight H200 GPUs, each Qwen3.5-9B recipe processed the same 512 trajectories (7,286–12,288 input tokens each). Throughput is summed across all eight GPUs.

| Recipe | Global batch | Supervised tokens/s | Peak per GPU (GiB) | Peak host memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Accelerate DDP (8 accumulation steps) | 64 | 17,365 | 137.1 | 54.6 |
| verl FSDP2 + Ulysses SP2 | 64 | 10,236 | 63.9 | 540.0 |
| verl FSDP2 + Ulysses SP2 | 128 | 10,413 | 101.2 | 919.5 |

With verl SP2, doubling the batch from 64 to 128 increased throughput by 1.7% and used an additional 379.5 GiB of host memory. [Full throughput report and launch settings](train_files/THROUGHPUT.md#throughput-on-the-same-512-trajectories)

### Long-trajectory SFT with StarRUA

With verl FSDP2 and Ulysses SP2, two H200 GPUs share each trajectory along the sequence dimension. Each row shows one Qwen3.5-9B training step. Input tokens are summed over the trajectories in that update.

| Trajectories in the update | Input tokens | Peak allocated GPU memory (GiB) | Peak reserved GPU memory (GiB) |
| --- | ---: | ---: | ---: |
| Two cached trajectories | 18,397 | 87.70 | 90.86 |
| Two raw JSONL rollouts, 28 camera frames | 29,629 | 87.70 | 90.94 |
| One complete trajectory, 66 camera frames | 152,696 | 87.70 | 92.46 |

[Long-trajectory validation](train_files/SEQUENCE_PARALLEL.md#two-gpu-validation-on-h200-gpus) · [Launch on multiple nodes](train_files/SEQUENCE_PARALLEL.md#run-sequence-parallel-sft-on-multiple-nodes)
