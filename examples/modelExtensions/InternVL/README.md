# InternVL3.5 Backbone for starVLA

Integrates the HF-format [InternVL3.5](https://huggingface.co/collections/OpenGVLab/internvl35) checkpoints
(`OpenGVLab/InternVL3_5-1B-HF`, `-2B-HF`, `-4B-HF`, ...) as VLM backbones for starVLA.

InternVL3.5 pairs an InternViT vision encoder with a Qwen2.5 / Qwen3 text tower and is Apache-2.0 licensed.
The 1B / 2B variants are low-cost alternatives to 4B/8B-class VLMs for fast VLA ablations.

## Quick Start

### Requirements

- `transformers >= 4.52.1` for `InternVLForConditionalGeneration` (the repository pin `transformers==4.57.0` works)
- InternVL3.5 weights in **HF format** (model ids ending in `-HF`); the original OpenGVLab format is not supported by this wrapper

### Smoke Test (single GPU)

```bash
export PYTHONPATH=$PWD
bash examples/modelExtensions/InternVL/run_libero_local_smoke.sh
# or pick a size / attention implementation:
MODEL_ID=OpenGVLab/InternVL3_5-2B-HF ATTN=sdpa bash examples/modelExtensions/InternVL/run_libero_local_smoke.sh
```

### Training (LIBERO)

Prepare the data once with `bash examples/simBenchmarks/LIBERO/data_preparation.sh` (see the LIBERO example README), then:

```bash
# InternVL3.5-1B + PI head, libero_all, 80K steps (upstream guideline)
bash examples/modelExtensions/InternVL/train_files/run_libero_train.sh

# Short single-GPU run
MAX_STEPS=3000 WARMUP_STEPS=100 SAVE_INTERVAL=1000 \
  bash examples/modelExtensions/InternVL/train_files/run_libero_train.sh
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

CUDA_VISIBLE_DEVICES=0 python examples/modelExtensions/InternVL/eval_libero_local.py \
  --ckpt playground/Checkpoints/internvl_pi_libero_all/checkpoints/steps_80000_pytorch_model.pt \
  --task-suite libero_spatial \
  --num-trials 50 \
  --results-out results/internvl_spatial.json
```

## Architecture

Mirrors the MiniCPM / Gemma4 integration pattern:

| File | Description |
|---|---|
| `starVLA/model/modules/vlm/InternVL3_5.py` | `_InternVL3_5_VL_Interface` — matches `_QWen3_5_VL_Interface` API |
| `starVLA/model/framework/VLM4A/InternVLPI.py` | `InternVL_PI(Qwen_PI)` thin subclass (layer-wise flow-matching head) |
| `starVLA/model/modules/vlm/__init__.py` | `internvl` dispatcher branch |
| `examples/modelExtensions/InternVL/eval_libero_local.py` | In-process LIBERO evaluation |

## Notes

- The wrapper surfaces `text_config.hidden_size` / `num_hidden_layers` (e.g. 1024 / 28 for the 1B variant);
  `QwenPI` auto-populates the layer-wise DiT hidden size and depth from the loaded VLM, so all sizes work.
- Images go through InternVL's native dynamic tiling; a 224×224 view becomes a single 448×448 tile
  (256 image tokens per view with the default processor).
- `sdpa` is the default attention implementation for portability; use `ATTN=flash_attention_2` only if your environment supports it.