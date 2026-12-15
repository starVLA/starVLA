# StarVLA Training Speed Presets

All training optimizations in Faster-starVLA are **opt-in and OFF by default**. Running any original upstream StarVLA command or YAML config without selecting a preset executes the exact unmodified upstream path (verified `1.003×–1.007×` and byte-identical peak VRAM across `QwenPI_v3`, `QwenGR00T`, and `QwenOFT`).

## Available Presets

| Preset | Precision Tier | `QwenPI_v3` Speedup (VRAM) | `QwenGR00T` Speedup (VRAM) | `QwenOFT` Speedup (VRAM) |
|---|---|---:|---:|---:|
| **`presets/fast.env`** (Stage-2 `r23`) | Localized Action DiT BF16 compute; FP32 master weights, grads, optimizer, norms, timestep & loss (passes Gate 2 `N1` `max_rel_loss=0.000966` & Gate 3 `+0.52σ / +0.15σ`) | **4.59×** official / **4.61×** same-machine (`60.19 → 46.55 GB`) | **3.15×** (`46.05 → 38.89 GB`) | **2.31×** (`41.86 → 37.38 GB`) |
| **`presets/fast_lossless_n1.env`** (Stage-1 `r16`) | Strictly lossless N1 (Action DiT stays full FP32; Gate 2 `N1` `max_rel_loss=0.000600`) | **3.20×** official / **3.22×** same-machine (`60.19 → 46.50 GB`) | **2.14×** (`46.05 → 38.83 GB`) | **2.07×** (`41.86 → 37.34 GB`) |

## One-Click Usage

Three equivalent ways to enable a preset without editing any YAML config:

```bash
# 1. One-click launcher script (loads presets/fast.env by default)
bash scripts/train_fast.sh --config_yaml <your_config.yaml> [extra overrides...]

# 2. Direct CLI flag on starVLA/training/train_starvla.py
python3 starVLA/training/train_starvla.py \
  --speed_preset presets/fast.env \
  --config_yaml <your_config.yaml>

# 3. Environment variable (works with python3 or accelerate launch)
STARVLA_PRESET=presets/fast.env python3 starVLA/training/train_starvla.py \
  --config_yaml <your_config.yaml>
```

To override any single switch on top of a preset (shell environment takes precedence over the preset file):

```bash
OPT_DIT_BF16=0 STARVLA_PRESET=presets/fast.env python3 starVLA/training/train_starvla.py --config_yaml <your_config.yaml>
```

To explicitly disable a preset even if `STARVLA_PRESET` is exported in your shell:

```bash
python3 starVLA/training/train_starvla.py --speed_preset null --config_yaml <your_config.yaml>
```

## Switch Reference

Every switch defaults to `0` (disabled) when unset.

| Switch | Layer / Affected Frameworks | `fast_lossless_n1.env` | `fast.env` | Description & Numerical Contract |
|---|---|---:|---:|---|
| `OPT_QWEN_SKIP_LM_HEAD` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Skip discarded `lm_head` logits via `logits_to_keep=slice(0, 0)` (exact N0) |
| `OPT_QWEN_NO_CACHE` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Disable `DynamicCache` KV allocation during training (`use_cache=False`, exact N0) |
| `OPT_QWEN_FLASH_ATTN` | VLM (`PI_v3`, `GR00T`, `OFT`) | `0` | `0` | Keep off; native PyTorch SDPA + right-padded FA2 GQA is faster without `_get_unpad_data` syncs |
| `OPT_FAST_QWEN_INPUTS` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | GPU image normalize/patchify + double-buffered pinned H2D staging (N1) |
| `OPT_FAST_QWEN_POS` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Cached Vision pos/rotary embeddings + sync-free CPU MRoPE & DeepStack `index_add_` (N0/N1) |
| `OPT_QWEN_FAST_FORWARD` | VLM (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | Direct Qwen3-VL forward bypassing 74 HF `@check_model_inputs` hooks/step + `index_copy` (N0/N1) |
| `OPT_QWEN_COMPILE` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Single-graph compiled shared Vision & LLM decoder blocks (N1) |
| `OPT_QWEN_RIGHT_PAD` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Right-padded sequence layout enabling unmasked native FA2 GQA (`is_causal=True, enable_gqa=True`, N1) |
| `OPT_QWEN_PAD_MULT` | VLM (`PI_v3`, `GR00T`, `OFT`) | `32` | `8` | Static sequence length multiple (`8` pads `144–149` to `152` in 1 CUDA Graph entry, N0) |
| `OPT_QWEN_MAX_AUTOTUNE` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `0` | Vision BF16 Triton GEMM autotune (superseded by 2-stream `OPT_CUBLASLT_VISION=1` in Stage-2) |
| `OPT_QWEN_TRITON_KERNELS` | VLM (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | Deterministic Triton LLM `RMSNorm`, `Add+RMSNorm`, and barrier-free 0-copy `QK-RMSNorm+RoPE` (N1) |
| `OPT_QWEN_VIS_TRITON` | VLM (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | Deterministic Triton Vision `LayerNorm`, `Add+LN`, and 0-copy-V `QKV-RoPE-Split` (N1) |
| `OPT_CUBLASLT_LLM` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Deterministic `CUBLAS_COMPUTE_32F` `cublasLt` GEMMs for LLM layers (N1) |
| `OPT_CUBLASLT_VISION` | VLM (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | Deterministic `cublasLt` GEMMs with fused `BGRADB` for Vision layers (N1) |
| `OPT_CUBLASLT_DIT` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | Deterministic `cublasLt` GEMMs for Action DiT layers (N1) |
| `OPT_CUBLASLT_PAR_STREAMS` | VLM + DiT (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | 2-stream concurrent `cublasLt` GEMMs inside CUDA Graph (`dx \|\| dw`, `gate \|\| up`, `q \|\| k \|\| v`, `beta=1` dx accum, N1) |
| `OPT_DIT_DEDUP_KV` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | Deduplicate K/V projections across `repeated_diffusion_steps` + fold `R*T_q` in SDPA (N0/N1) |
| `OPT_DIT_COMPILE` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | Single-graph compiled DiT blocks with `fallback_random=True` (N1) |
| `OPT_DIT_CHUNK_COMPILE` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | 6-block chunked DiT compilation with merged `to_k/to_v` GEMM (N1) |
| `OPT_DIT_MERGED_TEMB` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | Merge 6 `norm1.linear(silu(temb))` projections per chunk (N1) |
| `OPT_DIT_BF16` | DiT (`PI_v3`, `GR00T`) | `0` | `1` | Localized BF16 DiT block compute; keeps FP32 master weights, grads, optimizer, norms, timestep, decoder & loss (N2-localized; measures `N1` on Gate 2) |
| `OPT_DIT_BF16_FUSED_CAST` | DiT (`PI_v3`, `GR00T`) | `0` | `1` | Fused multi-tensor FP32↔BF16 DiT weight/grad packing (N1) |
| `OPT_DIT_BF16_TRITON_CAST` | DiT (`PI_v3`, `GR00T`) | `0` | `1` | 1-launch Triton FP32→BF16 weight packer for DiT chunks (N1) |
| `OPT_FAST_PROJECTORS` | Projectors (`PI_v3`) | `1` | `1` | Batched `torch.bmm` + compiled `LayerNorm` across 36 layerwise projectors (N1) |
| `OPT_FAST_PROJECTORS_V2` | Projectors (`PI_v3`) | `1` | `1` | Zero-copy 4D stacked `LLM → Projectors → DiT` pipeline + Triton FP32→BF16 weight stack (N1) |
| `OPT_DIT_SKIP_DEAD_TOKENS` | Pure Cross-DiT (`PI_v3`) | `1` | `1` | Skip 32 dead `future_tokens` in pure cross-attention DiT (`not interleave_self_attention`, auto-disabled for `GR00T`, N0/N1) |
| `OPT_FAST_SLICED_DROPOUT` | Pure Cross-DiT (`PI_v3`) | `1` | `1` | Bitwise-exact Triton Philox4x32-10 `sliced_dropout` + fused double-dropout-residual-add (N0) |
| `OPT_VIS_CUDAGRAPH` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Whole-stage zero-copy CUDA Graph for Qwen3-VL Vision (N0/N1) |
| `OPT_LLM_CUDAGRAPH` | VLM (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Whole-stage zero-copy CUDA Graph for Qwen3-VL LLM (N0/N1) |
| `OPT_DIT_CUDAGRAPH` | DiT (`PI_v3`, `GR00T`) | `1` | `1` | Whole-stage zero-copy CUDA Graph for Action DiT with async Philox RNG buffer update (N0/N1) |
| `OPT_CG_ZEROCOPY_GRADS` | All CG stages (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Direct static parameter-gradient assignment eliminating `10.74 GB/step` DtoD clones & `10.2 GB` VRAM (auto-disabled under DDP/hooks, N0) |
| `OPT_FAST_CLIP_GRAD` | Trainer (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Fast mixed-dtype `_foreach_norm` + scalar `_foreach_mul_` (N1) |
| `OPT_FUSED_CLIP_ADAMW` | Trainer (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Fuse gradient clipping into optimizer via GPU-resident `grad_scale` without `.item()` sync (N1) |
| `OPT_TRITON_ADAMW` | Optimizer (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Uint64-packed multi-tensor `TritonFusedAdamW` + 2-launch L2 grad norm (`1.75–1.86 TB/s`, drop-in `state_dict`, N1) |
| `OPT_TRITON_ADAMW_FAST_STEP` | Optimizer (`PI_v3`, `GR00T`, `OFT`) | `0` | `1` | 1-launch Triton step increment + cached/non-blocking double-buffered grad pointers (N0/N1) |
| `OPT_OVERLAP_ZERO_GRAD` | Trainer (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Overlap `zero_grad(set_to_none=True)` with async post-step AdamW kernels (N0) |
| `OPT_OVERLAP_GRAD_NORM` | Trainer (`PI_v3`, `GR00T`, `OFT`) | `0` | `0` | Side-stream grad norm (disabled by default due to SM contention on A100) |
| `OPT_PREFETCH_BATCH` | Trainer (`PI_v3`, `GR00T`, `OFT`) | `1` | `1` | Deterministic 1-step async CPU batch prefetch & pure-CPU QwenVL staging (N0) |
