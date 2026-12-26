# QwenGR00T Two-Stage ONNX / TensorRT Export

This directory provides a scoped, self-contained ONNX export and runtime verification pipeline for **`QwenGR00T`** (supporting both `Qwen3-VL` and `Qwen2.5-VL` backbones) without modifying core training or model code.

## Architecture & Tensor Contract

`Qwen_GR00T.predict_action` is split into two ONNX graphs while keeping multimodal preprocessing (`build_qwenvl_inputs`: chat template, tokenization, image patchification) and 3D mRoPE index computation on the host side:

1. **`vlm_encoder.onnx`** (`QwenGR00TVLMEncoderWrapper`)
   - Wraps the inner Qwen-VL backbone (`qwen_vl_interface.model.model`) and **skips `lm_head`**.
   - Auto-detects at export time whether `vlm_model(..., output_hidden_states=True).hidden_states[-1]` is pre-`language_model.norm` (`Qwen3-VL` in `transformers==4.57`) or post-norm (`Qwen2.5-VL`) so exported features match `Qwen_GR00T.predict_action`.
   - **Inputs**:
     - `input_ids`: `int64 [B, L]` (dynamic `B`, `L`)
     - `attention_mask`: `int64 [B, L]` (dynamic `B`, `L`)
     - `position_ids`: `int64 [3, B, L]` (dynamic `B`, `L`; computed in pure NumPy by `QwenGR00TONNXPolicy` from `export_meta.json`, so deployment does not require PyTorch model weights)
     - `pixel_values`: `float16/float32 [N_patches, C_patch]` (fixed per `(image_size, num_views)`; `image_grid_thw` is baked as a constant buffer and validated at runtime)
   - **Output**:
     - `vl_embs`: `float16/float32 [B, L, H]`
   - Weights >1.5 GB are consolidated into a single external-data sidecar (`vlm_encoder.onnx.data`).

2. **`action_head.onnx`** (`QwenGR00TActionHeadStepWrapper`)
   - Exports a **single Euler denoising step** of `FlowmatchingActionHead` (`DiT` + encoders/decoder).
   - **Inputs**:
     - `vl_embs`: `float16/float32 [B, L, H]` (dynamic `B`, `L`)
     - `encoder_attention_mask`: `bool [B, L]` (dynamic `B`, `L`)
     - `noisy_actions`: `float16/float32 [B, action_horizon, action_dim]` (dynamic `B`)
     - `timestep`: `int64 [B]` (dynamic `B`)
     - `state` *(optional, when `use_state=True`)*: `float16/float32 [B, S, state_dim]` (dynamic `B`)
   - **Output**:
     - `pred_velocity`: `float16/float32 [B, action_horizon, action_dim]`
   - Keeping the Euler loop outside the graph avoids dynamic loop ops and keeps `num_inference_timesteps` adjustable at runtime without re-exporting.

All contract metadata (`image_size`, `num_views`, `fixed_image_grid_thw`, `mrope_config`, `action_horizon`, `action_dim`, `use_state`, etc.) is stored in `export_meta.json`.

## Quick Start

Export, verify PyTorch vs ONNX Runtime / TensorRT numerical parity, and benchmark latency:

```bash
python -m deployment.onnx.export_qwen_groot \
  --ckpt /path/to/run/checkpoints/steps_20000_pytorch_model.pt \
  --output-dir /path/to/export_dir \
  --config-override framework.qwenvl.base_vlm=Qwen/Qwen3-VL-4B-Instruct \
  --image-size 224 224 \
  --num-views 1 \
  --dtype fp16 \
  --verify \
  --benchmark \
  --trt
```

Programmatic inference (supports per-stage execution providers):

```python
from deployment.onnx import QwenGR00TONNXPolicy

policy = QwenGR00TONNXPolicy(
    "/path/to/export_dir",
    vlm_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    action_providers=[
        ("TensorrtExecutionProvider", {"trt_fp16_enable": True}),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
    qwen_vl_interface=framework.qwen_vl_interface,  # optional; omit if passing prebuilt tensors
)
actions = policy.predict_action(examples)["normalized_actions"]
```

## Known Operator & Static-Shape Constraints

Observed and handled during export on `torch==2.6.0`, `transformers==4.57.0`, `diffusers==0.39.0`, `onnxruntime-gpu==1.22.0`, and `tensorrt==10.16`:

1. **`transformers` `create_causal_mask` (`torch.vmap`)**: `transformers>=4.53` generates 4D causal masks via `torch.vmap`, which fails TorchScript ONNX export (`RuntimeError: _Map_base::at`). `QwenGR00TVLMEncoderWrapper` precomputes a pure `arange`-based 4D additive causal + padding mask (avoiding `EyeLike`/`Trilu`, which ORT lacks bool kernels for) to hit `create_causal_mask`'s 4D early-exit path.
2. **`Qwen3VLTextModel._deepstack_process` (boolean fancy-index mutation)**: In-place `hidden_states[visual_pos_masks, :] += visual_embeds` produces a mismatched broadcast `Add` node in ONNX. Replaced inside the export wrapper with mathematically identical `hidden_states + torch.zeros_like(hidden_states).masked_scatter(mask, visual_embeds)`.
3. **3D mRoPE `get_rope_index` & ViT `image_grid_thw`**: `get_rope_index` relies on Python loops / `.tolist()` / `argwhere`; `position_ids` (`[3, B, L]`) is therefore computed on the host in pure NumPy (`compute_qwen_vl_mrope_position_ids`, bit-exact against HF `get_rope_index`). Similarly, Qwen-VL's ViT traces `image_grid_thw`-dependent slicing (`cu_seqlens` / `window_index`) as static constants, so `image_grid_thw` is baked into `vlm_encoder.onnx` (this also avoids a TensorRT shape-tensor profile error `Error Code 4` on `[N_imgs, 3]`) and validated at runtime. Re-export if changing camera count or image resolution; prompt length `L` and `num_inference_timesteps` remain dynamic.
4. **Attention backends**: `flash_attention_2` is not ONNX-exportable; the exporter temporarily switches the VLM to `eager` and Diffusers `DiT` attention to an ONNX-safe MatMul+Softmax+MatMul processor supporting boolean `encoder_attention_mask` (avoiding legacy `AttnProcessor`'s `baddbmm` bool-mask failure), then restores original modules on exit.
5. **TensorRT FP16 precision caveat on `Qwen3-VL`**: Enabling `trt_fp16_enable=True` on `vlm_encoder.onnx` causes FP16 intermediate overflow on Qwen3-VL's large pre-norm outlier activations (dropping E2E cosine similarity to `0.43`). Keeping **`trt_fp16_enable=False` for `vlm_encoder.onnx`** (while still executing exported FP16 weights) together with **`trt_fp16_enable=True` for `action_head.onnx`** completely eliminates overflow (`cosine_sim = 0.99998`) and achieves **4.0× E2E speedup**.

## Verification & Latency Results

Measured on **1× NVIDIA H20 (96 GB)** with the public 4.6B checkpoint **`StarVLA/Qwen3VL-GR00T-Bridge-RT-1`** (`steps_20000_pytorch_model.pt`, `Qwen3-VL-4B-Instruct` + 157M `DiT-B`, 224×224 single view, `action_horizon=16`, `num_inference_timesteps=4`, exported FP16, `opset=17`, 5 warmup + 20 timed iterations):

| Backend | VLM Encoder (mean / p50) | Action Head ×4 (mean / p50) | E2E Total (mean / p50) | Speedup | E2E Mean Abs Diff | E2E Max Abs Diff | E2E Cosine Sim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch (CUDA, fp16) | 47.93 / 48.60 ms | 38.02 / 39.44 ms | 85.96 / 88.08 ms | 1.00× | — | — | 1.00000 |
| ORT-CUDA (fp16) | 27.06 / 26.62 ms | 17.86 / 17.48 ms | 44.92 / 44.26 ms | 1.91× | `3.22e-3` | `5.86e-2` | 0.99886 |
| Hybrid (ORT-CUDA VLM + TRT-FP16 Action Head) | 26.82 / 26.62 ms | 4.79 / 4.75 ms | 31.61 / 31.40 ms | 2.72× | `3.54e-3` | `6.54e-2` | 0.99862 |
| **Full TRT (TRT VLM `fp16_enable=False` + TRT-FP16 Action Head)** | **16.82 / 16.64 ms** | **4.64 / 4.65 ms** | **21.46 / 21.17 ms** | **4.00×** | **`5.81e-4`** | **`5.62e-3`** | **0.99998** |

Export artifact sizes: `vlm_encoder.onnx` (3.4 MB) + `vlm_encoder.onnx.data` (8.3 GB) + `action_head.onnx` (307 MB) + `export_meta.json` (1.2 KB).

## Running Unit Tests

CPU-only tests (no GPU or weight downloads required; exercises real tiny `Qwen3VLForConditionalGeneration`, `Qwen2_5_VLForConditionalGeneration`, and `FlowmatchingActionHead`):

```bash
pytest -v tests/test_qwen_groot_onnx_export.py
```
