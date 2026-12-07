# 🚀 LIBERO Evaluation

This document provides instructions for reproducing our **experimental results** with LIBERO.  
The evaluation process consists of two main parts:  

1. Setting up the `LIBERO` environment and dependencies.  
2. Running the evaluation by launching services in both `starVLA` and `LIBERO` environments.  

We have verified that this workflow runs successfully on both **NVIDIA A100** and **RTX 4090** GPUs.  

> 💡 **AMD GPU Support:** Community members have verified that starVLA also works on **AMD Instinct MI300X** GPUs with ROCm 6.4 — with zero source code changes. The only modification needed is setting `--framework.qwenvl.attn_implementation sdpa`. For a detailed setup guide and benchmark results, see [Issue #254](https://github.com/starVLA/starVLA/issues/254).

> ⚡ **Fast Evaluation (Optional):** For one-command runtime setup and accelerated LIBERO evaluation (`1.12×` at `K1/G1` with 500/500 episode parity; up to `9.07×` eval speedup at `K12/G3 --cuda-mps`), see [`examples/modelExtensions/RoboScope-Kit`](../../modelExtensions/RoboScope-Kit/README.md#libero).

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

To set up the environment, please first follow the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) to install the base `LIBERO` environment.  

⚠️ **Common issue:** LIBERO defaults to Python 3.8, but the syntax updates between 3.8 and 3.10 are substantial. **We verified that using Python 3.10 avoids many issues**. 


Afterwards, inside the `LIBERO` environment, install the following dependencies:  

```bash
pip install tyro matplotlib mediapy websockets msgpack
pip install numpy==1.24.4 mujoco==3.2.3
```

---

## 🚀 2. Evaluation Workflow

The evaluation should be run **from the repository root** using **two separate terminals**, one for each environment:  

- **starVLA environment**: runs the inference server.  
- **LIBERO environment**: runs the simulation.  

### Step 1. Start the server (starVLA environment)

In the first terminal, activate the `starVLA` conda environment and run:  

```bash
bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh
```

⚠️ **Note:** Please ensure that you specify the correct checkpoint path in `examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh`  

### Released Qwen3-PI LIBERO checkpoint compatibility

PR #373 introduced the canonical LayerwiseFM path used by current and newly
trained models. The released `StarVLA/Qwen3-VL-PI-LIBERO-4in1` checkpoint was
trained with historical LayerwiseFM semantics, so evaluate that checkpoint with
the compatibility override below:

```bash
CKPT=/path/to/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \
USE_CANONICAL_FORWARD=false \
bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh
```

When `USE_CANONICAL_FORWARD` is unset, the server keeps the canonical default.
Do not edit the checkpoint `config.yaml`; use the launcher override instead.
The released checkpoint config uses 4 inference steps.


---

### Step 2. Start the simulation (LIBERO environment)

In the second terminal, activate the `LIBERO` conda environment and run:  

```bash
bash examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh
```
⚠️ **Note:** Please ensure that you specify the correct checkpoint path in `eval_libero.sh` to load action unnormalization stats. 

Also ensure the environment variables at the top of `eval_libero.sh` are correctly set.

Finally, each result will also save a video for visualization, as shown below:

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

### Train Qwen4-OFT on all four LIBERO suites

The Qwen4-OFT recipe pairs the Qwen4-35B-A3B vision-language backbone with StarVLA's existing continuous action head. Each training example contains a task instruction, the external and wrist camera views at one timestep, and eight consecutive 7-D control targets. Qwen4 encodes both images and the instruction in one forward pass. The MLP reads the final hidden states at eight action slots and trains with mean absolute error. The recipe uses the Qwen4 vocabulary token `◆` once per slot. [OFT framework](../../../starVLA/model/framework/VLM4A/QwenOFT.py) · [Qwen4 backbone](../../../starVLA/model/modules/vlm/QWen4.py) · [LIBERO recipe](train_files/qwen4_oft.yaml)

Use a Transformers build that supports `qwen4_moe` and a trusted Hugging Face model directory containing the weights, tokenizer and image processor. `QWEN4_MODEL` can point to the base model or a Qwen4 StarRUA checkpoint exported to Hugging Face format. The action head is initialized at the start of training.

```bash
export QWEN4_MODEL=models/Qwen4-35B-A3B
export LIBERO_DATA_ROOT=playground/Datasets/LEROBOT_LIBERO_DATA
STARVLA_DISABLE_DEEPSPEED=1 WANDB_MODE=disabled accelerate launch \
  --config_file examples/simBenchmarks/LIBERO/train_files/qwen4_oft_fsdp2.yaml \
  --num_cpu_threads_per_process 12 --module starVLA.training.train_starvla \
  --config_yaml examples/simBenchmarks/LIBERO/train_files/qwen4_oft.yaml
```

The `libero_all` mixture samples Spatial, Object, Goal and LIBERO-10 with equal weights. The default run uses AdamW for eight optimizer updates and jointly trains the backbone and action head. With two GPUs and one example per GPU, it processes 16 examples in total. FSDP2 shards the model and offloads the shards and optimizer state to host memory. The default dataset layout is LeRobot v3.0. For the v2 data from the preparation script above, pass `--datasets.vla_data.lerobot_version v2.0`.

A two-GPU run with seed 42 processed 2 Spatial, 5 Object, 3 Goal and 6 LIBERO-10 examples. Both ranks recorded weight changes in the vision encoder, MoE router, routed and shared experts, and action head. After reloading the exported policy, one observation from each suite produced eight finite 7-D actions.

For a longer run, set `--trainer.max_train_steps` to the intended update count. The first intermediate checkpoint is saved at optimizer update 10,000, then every 10,000 updates. At the end it writes a full policy to `playground/Checkpoints/qwen4_oft_libero/final_model/pytorch_model.pt`, with action normalization statistics and the resolved configuration in the run directory.
