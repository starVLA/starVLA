# Opt-in VLM LoRA / PEFT Support

StarVLA supports optional PEFT LoRA fine-tuning on the VLM backbone while continuing to train non-VLM modules (such as `action_model`) end-to-end. LoRA is **disabled by default** and introduces no behavior change when omitted.

## Prerequisites

```bash
pip install peft
```

## Configuration

Add a `framework.vlm.lora` block to your YAML config (or pass via OmegaConf CLI overrides):

```yaml
framework:
  vlm:
    lora:
      enabled: true
      r: 16
      lora_alpha: 32
      lora_dropout: 0.05
      bias: none
      target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
      save_adapter_only: true
      merge_on_load: false

trainer:
  # PEFT automatically freezes non-LoRA VLM base weights; do not also list
  # `qwen_vl_interface` in `freeze_modules` (doing so raises a ValueError).
  freeze_modules: ""
```

See [examples/modelExtensions/VlmLoRA/starvla_qwen_groot_lora_libero.yaml](../examples/modelExtensions/VlmLoRA/starvla_qwen_groot_lora_libero.yaml) for a complete example config.

## Joint Checkpoint Contract

When VLM LoRA and `action_model` are trained together, checkpoint saving and loading preserve **both** parts:

- **`save_adapter_only: true`** (default when LoRA is enabled):
  Saves a self-contained directory (`checkpoints/steps_<N>_lora/` and `final_model/`):
  - `vlm_adapter/` — standard PEFT `save_pretrained` output (`adapter_config.json`, `adapter_model.safetensors`)
  - `non_vlm_trainable.{pt,safetensors}` — full state dict of all non-VLM modules (`action_model`, projectors, buffers)
  - `lora_manifest.json` — contract metadata (`format_version`, `vlm_target_attr`, `base_vlm`, `non_vlm_weights_file`, `step`)
- **`save_adapter_only: false`**:
  Saves the standard full `.pt` / `.safetensors` state dict (containing the PEFT-wrapped VLM and all other modules).

### Loading for Evaluation / Deployment

`baseframework.from_pretrained()` automatically detects both layouts:

```python
from starVLA.model.framework.base_framework import baseframework

# Keep LoRA adapter attached
model = baseframework.from_pretrained("path/to/run/checkpoints/steps_2000_lora")

# Or merge LoRA into the base VLM weights for zero-overhead inference
model = baseframework.from_pretrained("path/to/run/checkpoints/steps_2000_lora", merge_lora=True)
```

### Resuming Training (`trainer.is_resume: true`)

`_get_latest_checkpoint()` discovers `steps_<N>_lora` directories alongside legacy `.pt` / `.safetensors` files. On resume, adapter weights are loaded in-place via `peft.set_peft_model_state_dict` and non-VLM weights are strictly verified and restored, preserving live optimizer parameter references.

### Starting LoRA Fine-Tuning from a Non-LoRA Pretrained Checkpoint

When `trainer.pretrained_checkpoint` points to a standard (non-LoRA) checkpoint and `trainer.is_resume` is `false`, `train_starvla.py` loads those weights into the unwrapped base model first and applies LoRA afterward, ensuring pretrained VLM weights are preserved before PEFT wraps target modules.

## Verification Results

Measured on **1× NVIDIA H20 (96 GB)** with **`QwenGR00T`** (`Qwen/Qwen3-VL-4B-Instruct` + 157M `DiT-B`, 4.6B total params, batch size 4, 224×224 RGB, `action_horizon=8`, AdamW mixed precision with BF16 autocast and VLM gradient checkpointing):

| Mode | Trainable Params (VLM / Head) | Peak VRAM | Step Time | Checkpoint Size |
| --- | --- | ---: | ---: | ---: |
| Full Fine-Tuning | 4,599.29 M (4,437.82 M / 161.47 M) | 85.80 GB | 589.7 ms | 9,514.5 MB |
| Frozen VLM (`freeze_modules: qwen_vl_interface`) | 161.47 M (0.00 M / 161.47 M) | 44.56 GB | 260.8 ms | 9,514.5 MB |
| **VLM LoRA (`r=16, α=32, q/k/v/o_proj`) + Full Head** | **173.27 M (11.80 M / 161.47 M)** | **45.74 GB (-46.7%)** | **496.2 ms** | **330.6 MB (-96.5%)** |

- Joint checkpoint breakdown (`save_adapter_only: true`, `safetensors`): `vlm_adapter/` **22.5 MB** + `non_vlm_trainable.safetensors` **308.0 MB** + `lora_manifest.json` (<1 KB).
- Real 4.6B `train → save_adapter_only → from_pretrained` parity (`predict_action` with shared noise seed): **`max_abs_diff = 0.0`**.
- Real 4.6B warm `is_resume` parity (in-place reload with live AdamW parameter identity preserved): **`max_abs_diff = 0.0`**.
- `merge_lora=True` (`merge_and_unload`): `max_abs_diff < 1e-5` in FP32 unit tests (`0.031` in BF16 on the 36-layer 4B model due to BF16 weight merge rounding).

## Running Unit Tests

CPU-only tests covering disabled no-op, optimizer frozen-param filtering, `save_adapter_only` (`pt` & `safetensors`), full state-dict reload, `merge_lora=True`, warm `is_resume` optimizer reference preservation, strict non-VLM key checks, and `freeze_modules` conflict validation:

```bash
pytest -v tests/test_vlm_lora.py
```
