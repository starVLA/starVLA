# SmolVLM2 Backbone for starVLA

Integrates [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
(`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `HuggingFaceTB/SmolVLM2-2.2B-Instruct`) as VLM backbones for starVLA.

SmolVLM2 uses the Idefics3 architecture (SigLIP vision encoder + SmolLM2 text tower with a pixel-shuffle
connector) and is Apache-2.0 licensed. The 500M variant is one of the smallest capable VLMs, making it a
low-cost backbone for fast VLA ablations and edge deployment.

## Quick Start

### Requirements

- `transformers >= 4.50.0` for `SmolVLMForConditionalGeneration` (the repository pin `transformers==4.57.0` works)
- `num2words` (`pip install num2words`) — required by the SmolVLM processor in transformers
- SmolVLM2 weights from Hugging Face (`HuggingFaceTB/SmolVLM2-*`)

### Smoke Test (single GPU)

```bash
export PYTHONPATH=$PWD
bash examples/modelExtensions/SmolVLM2/run_libero_local_smoke.sh
# or pick a size / attention implementation:
MODEL_ID=HuggingFaceTB/SmolVLM2-2.2B-Instruct ATTN=sdpa bash examples/modelExtensions/SmolVLM2/run_libero_local_smoke.sh
```

### Training (LIBERO)

Prepare the data once with `bash examples/simBenchmarks/LIBERO/data_preparation.sh` (see the LIBERO example README), then:

```bash
# SmolVLM2-500M + PI head, libero_all, 80K steps (upstream guideline)
bash examples/modelExtensions/SmolVLM2/train_files/run_libero_train.sh

# Short single-GPU run
MAX_STEPS=3000 WARMUP_STEPS=100 SAVE_INTERVAL=1000 \
  bash examples/modelExtensions/SmolVLM2/train_files/run_libero_train.sh
```

The default config trains the flow-matching head on a **frozen** backbone
(`freeze_modules: 'qwen_vl_interface'`, the same default as the LIBERO example YAML),
which fits a single 24 GB GPU. Pass `FREEZE_MODULES=''` for full fine-tuning like the
upstream multi-GPU recipe.

### Evaluation

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
export LIBERO_HOME=/path/to/LIBERO
export LIBERO_CONFIG_PATH=$LIBERO_HOME/libero
export MUJOCO_GL=osmesa

CUDA_VISIBLE_DEVICES=0 python examples/modelExtensions/SmolVLM2/eval_libero_local.py \
  --ckpt playground/Checkpoints/smolvlm2_pi_libero_all/checkpoints/steps_80000_pytorch_model.pt \
  --task-suite libero_spatial \
  --num-trials 50 \
  --results-out results/smolvlm2_spatial.json
```

## Architecture

Mirrors the MiniCPM / Gemma4 integration pattern:

| File | Description |
|---|---|
| `starVLA/model/modules/vlm/SmolVLM2.py` | `_SmolVLM2_VL_Interface` — matches `_QWen3_5_VL_Interface` API |
| `starVLA/model/framework/VLM4A/SmolVLM2PI.py` | `SmolVLM2_PI(Qwen_PI)` thin subclass (layer-wise flow-matching head) |
| `starVLA/model/modules/vlm/__init__.py` | `smolvlm` dispatcher branch |
| `examples/modelExtensions/SmolVLM2/eval_libero_local.py` | In-process LIBERO evaluation |

## Notes

- The wrapper surfaces `text_config.hidden_size` / `num_hidden_layers` (e.g. 960 / 32 for the 500M variant);
  `QwenPI` auto-populates the layer-wise DiT hidden size and depth from the loaded VLM.
- The processor returns `pixel_attention_mask` alongside `attention_mask`; padded image patches are
  masked out inside the vision encoder, and text padding is masked in the action head's cross-attention.
- `sdpa` is the default attention implementation for portability; use `ATTN=flash_attention_2` only if your environment supports it.