# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

import os
import threading
import types
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
    repeat_kv,
)

from starVLA.model.tools import has_flash_attn  # unified flash-attn detection (GPU / NPU)
from starVLA.training.trainer_utils import initialize_overwatch

try:
    from transformers import Qwen3VLMoeForConditionalGeneration
except ImportError as _import_err:  # pragma: no cover
    Qwen3VLMoeForConditionalGeneration = None
    _QWEN3_MOE_IMPORT_ERROR = _import_err
else:
    _QWEN3_MOE_IMPORT_ERROR = None

try:
    import torchvision.transforms.v2.functional as _TVF
except Exception:
    _TVF = None

try:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as _qwen_smart_resize
except Exception:
    _qwen_smart_resize = None


def _qwen3_rms_norm_fn(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(orig_dtype)


_QWEN_LLM_LINEAR_FN = F.linear
_QWEN_LLM_PAIR_FN = None
_QWEN_LLM_TRIPLE_FN = None
_QWEN_VIS_LINEAR_FN = F.linear
_QWEN_TRITON_RMSNORM_FN = None
_QWEN_TRITON_RMSNORM_RES_FN = None
_QWEN_TRITON_ADD_RMSNORM_FN = None
_QWEN_TRITON_QK_ROPE_FN = None
_QWEN_VIS_TRITON_LN_RES_FN = None
_QWEN_VIS_TRITON_ADD_LN_FN = None
_QWEN_VIS_TRITON_QKV_ROPE_FN = None


def _configure_qwen_cublaslt_linears():
    global _QWEN_LLM_LINEAR_FN, _QWEN_LLM_PAIR_FN, _QWEN_LLM_TRIPLE_FN, _QWEN_VIS_LINEAR_FN
    global _QWEN_TRITON_RMSNORM_FN, _QWEN_TRITON_RMSNORM_RES_FN, _QWEN_TRITON_ADD_RMSNORM_FN, _QWEN_TRITON_QK_ROPE_FN
    global _QWEN_VIS_TRITON_LN_RES_FN, _QWEN_VIS_TRITON_ADD_LN_FN, _QWEN_VIS_TRITON_QKV_ROPE_FN
    use_llm = os.environ.get("OPT_CUBLASLT_LLM", "0") == "1" or os.environ.get("OPT_CUBLASLT_LINEAR", "0") == "1"
    use_vis = os.environ.get("OPT_CUBLASLT_VISION", "0") == "1"
    use_par = os.environ.get("OPT_CUBLASLT_PAR_STREAMS", "0") == "1"
    use_triton_k = os.environ.get("OPT_QWEN_TRITON_KERNELS", "0") == "1"
    use_vis_triton = os.environ.get("OPT_QWEN_VIS_TRITON", "0") == "1"

    _QWEN_TRITON_RMSNORM_FN = None
    _QWEN_TRITON_RMSNORM_RES_FN = None
    _QWEN_TRITON_ADD_RMSNORM_FN = None
    _QWEN_TRITON_QK_ROPE_FN = None
    _QWEN_VIS_TRITON_LN_RES_FN = None
    _QWEN_VIS_TRITON_ADD_LN_FN = None
    _QWEN_VIS_TRITON_QKV_ROPE_FN = None
    if use_triton_k or use_vis_triton:
        try:
            from starVLA.model.modules.vlm.qwen3_triton_ops import (
                is_available as qwen3_triton_avail,
                qwen3_add_rmsnorm_triton,
                qwen3_qk_rmsnorm_rope_triton,
                qwen3_rmsnorm_res_triton,
                qwen3_rmsnorm_triton,
                qwen3_vis_add_ln_triton,
                qwen3_vis_ln_res_triton,
                qwen3_vis_qkv_rope_triton,
            )
            if qwen3_triton_avail():
                if use_triton_k:
                    _QWEN_TRITON_RMSNORM_FN = qwen3_rmsnorm_triton
                    _QWEN_TRITON_RMSNORM_RES_FN = qwen3_rmsnorm_res_triton
                    _QWEN_TRITON_ADD_RMSNORM_FN = qwen3_add_rmsnorm_triton
                    _QWEN_TRITON_QK_ROPE_FN = qwen3_qk_rmsnorm_rope_triton
                if use_vis_triton:
                    _QWEN_VIS_TRITON_LN_RES_FN = qwen3_vis_ln_res_triton
                    _QWEN_VIS_TRITON_ADD_LN_FN = qwen3_vis_add_ln_triton
                    _QWEN_VIS_TRITON_QKV_ROPE_FN = qwen3_vis_qkv_rope_triton
        except Exception:
            pass

    if use_llm or use_vis:
        try:
            from starVLA.model.modules.cublaslt_linear import (
                cublaslt_linear_fast,
                cublaslt_linear_pair_fast,
                cublaslt_linear_triple_fast,
                is_available,
            )
            if is_available():
                _QWEN_LLM_LINEAR_FN = cublaslt_linear_fast if use_llm else F.linear
                _QWEN_LLM_PAIR_FN = cublaslt_linear_pair_fast if (use_llm and use_par) else None
                _QWEN_LLM_TRIPLE_FN = cublaslt_linear_triple_fast if (use_llm and use_par) else None
                _QWEN_VIS_LINEAR_FN = cublaslt_linear_fast if use_vis else F.linear
                return
        except Exception:
            pass
    _QWEN_LLM_LINEAR_FN = F.linear
    _QWEN_LLM_PAIR_FN = None
    _QWEN_LLM_TRIPLE_FN = None
    _QWEN_VIS_LINEAR_FN = F.linear


def _qwen_llm_linear(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _QWEN_LLM_LINEAR_FN(x, w, b)


def _qwen_llm_linear_pair(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
    if _QWEN_LLM_PAIR_FN is not None:
        return _QWEN_LLM_PAIR_FN(x, w1, w2)
    return _QWEN_LLM_LINEAR_FN(x, w1, None), _QWEN_LLM_LINEAR_FN(x, w2, None)


def _qwen_llm_linear_triple(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor):
    if _QWEN_LLM_TRIPLE_FN is not None:
        return _QWEN_LLM_TRIPLE_FN(x, w1, w2, w3)
    return (
        _QWEN_LLM_LINEAR_FN(x, w1, None),
        _QWEN_LLM_LINEAR_FN(x, w2, None),
        _QWEN_LLM_LINEAR_FN(x, w3, None),
    )


def _qwen_vis_linear(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _QWEN_VIS_LINEAR_FN(x, w, b)


def _qwen3_decoder_layer_gqa_eager(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w_in_ln: torch.Tensor,
    w_post_ln: torch.Tensor,
    eps: float,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_k_norm: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
) -> torch.Tensor:
    if _QWEN_TRITON_RMSNORM_RES_FN is not None:
        residual, h = _QWEN_TRITON_RMSNORM_RES_FN(hidden_states, w_in_ln, eps)
    elif _QWEN_TRITON_RMSNORM_FN is not None:
        residual = hidden_states
        h = _QWEN_TRITON_RMSNORM_FN(hidden_states, w_in_ln, eps)
    else:
        residual = hidden_states
        h = _qwen3_rms_norm_fn(hidden_states, w_in_ln, eps)
    bsz, seq_len, _ = h.shape
    q_lin, k_lin, v_lin = _qwen_llm_linear_triple(h, w_q, w_k, w_v)
    q_lin = q_lin.view(bsz, seq_len, num_heads, head_dim)
    k_lin = k_lin.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v_lin.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    if _QWEN_TRITON_QK_ROPE_FN is not None:
        q, k = _QWEN_TRITON_QK_ROPE_FN(q_lin, k_lin, w_q_norm, w_k_norm, cos, sin, eps)
    else:
        q = _qwen3_rms_norm_fn(q_lin, w_q_norm, eps).transpose(1, 2)
        k = _qwen3_rms_norm_fn(k_lin, w_k_norm, eps).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    attn_out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
        scale=scaling,
        enable_gqa=(num_heads != num_kv_heads),
    )
    attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim)
    o_out = _qwen_llm_linear(attn_out, w_o)
    if _QWEN_TRITON_ADD_RMSNORM_FN is not None:
        residual2, h2 = _QWEN_TRITON_ADD_RMSNORM_FN(residual, o_out, w_post_ln, eps)
    else:
        h = residual + o_out
        residual2 = h
        h2 = _qwen3_rms_norm_fn(h, w_post_ln, eps)
    gate_out, up_out = _qwen_llm_linear_pair(h2, w_gate, w_up)
    mlp_out = _qwen_llm_linear(F.silu(gate_out) * up_out, w_down)
    return residual2 + mlp_out


def _qwen3_decoder_layer_eager(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    w_in_ln: torch.Tensor,
    w_post_ln: torch.Tensor,
    eps: float,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_k_norm: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
) -> torch.Tensor:
    if _QWEN_TRITON_RMSNORM_RES_FN is not None:
        residual, h = _QWEN_TRITON_RMSNORM_RES_FN(hidden_states, w_in_ln, eps)
    elif _QWEN_TRITON_RMSNORM_FN is not None:
        residual = hidden_states
        h = _QWEN_TRITON_RMSNORM_FN(hidden_states, w_in_ln, eps)
    else:
        residual = hidden_states
        h = _qwen3_rms_norm_fn(hidden_states, w_in_ln, eps)
    bsz, seq_len, _ = h.shape
    q_lin, k_lin, v_lin = _qwen_llm_linear_triple(h, w_q, w_k, w_v)
    q_lin = q_lin.view(bsz, seq_len, num_heads, head_dim)
    k_lin = k_lin.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v_lin.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    if _QWEN_TRITON_QK_ROPE_FN is not None:
        q, k = _QWEN_TRITON_QK_ROPE_FN(q_lin, k_lin, w_q_norm, w_k_norm, cos, sin, eps)
    else:
        q = _qwen3_rms_norm_fn(q_lin, w_q_norm, eps).transpose(1, 2)
        k = _qwen3_rms_norm_fn(k_lin, w_k_norm, eps).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    n_rep = num_heads // num_kv_heads
    if n_rep != 1:
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)
    attn_out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=(attention_mask is None),
        scale=scaling,
    )
    attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim)
    o_out = _qwen_llm_linear(attn_out, w_o)
    if _QWEN_TRITON_ADD_RMSNORM_FN is not None:
        residual2, h2 = _QWEN_TRITON_ADD_RMSNORM_FN(residual, o_out, w_post_ln, eps)
    else:
        h = residual + o_out
        residual2 = h
        h2 = _qwen3_rms_norm_fn(h, w_post_ln, eps)
    gate_out, up_out = _qwen_llm_linear_pair(h2, w_gate, w_up)
    mlp_out = _qwen_llm_linear(F.silu(gate_out) * up_out, w_down)
    return residual2 + mlp_out


def _qwen3_vision_block_eager(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_chunks: int,
    chunk_len: int,
    num_heads: int,
    head_dim: int,
    norm1_w: torch.Tensor,
    norm1_b: torch.Tensor,
    norm2_w: torch.Tensor,
    norm2_b: torch.Tensor,
    qkv_w: torch.Tensor,
    qkv_b: torch.Tensor,
    proj_w: torch.Tensor,
    proj_b: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    act_approximate: str,
) -> torch.Tensor:
    dim = hidden_states.shape[-1]
    if _QWEN_VIS_TRITON_LN_RES_FN is not None:
        hidden_states, h = _QWEN_VIS_TRITON_LN_RES_FN(hidden_states, norm1_w, norm1_b, 1e-6)
    else:
        h = F.layer_norm(hidden_states, (dim,), norm1_w, norm1_b, 1e-6)
    seq_len = h.shape[0]
    qkv = _qwen_vis_linear(h, qkv_w, qkv_b)
    if _QWEN_VIS_TRITON_QKV_ROPE_FN is not None:
        q, k, v = _QWEN_VIS_TRITON_QKV_ROPE_FN(qkv, cos, sin, n_chunks, chunk_len, num_heads, head_dim)
    else:
        q, k, v = qkv.reshape(seq_len, 3, num_heads, head_dim).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.view(n_chunks, chunk_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(n_chunks, chunk_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(n_chunks, chunk_len, num_heads, head_dim).transpose(1, 2)
    attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    attn_out = attn_out.transpose(1, 2).reshape(seq_len, dim)
    proj_out = _qwen_vis_linear(attn_out, proj_w, proj_b)
    if _QWEN_VIS_TRITON_ADD_LN_FN is not None:
        hidden_states, h2 = _QWEN_VIS_TRITON_ADD_LN_FN(hidden_states, proj_out, norm2_w, norm2_b, 1e-6)
    else:
        hidden_states = hidden_states + proj_out
        h2 = F.layer_norm(hidden_states, (dim,), norm2_w, norm2_b, 1e-6)
    mlp_out = _qwen_vis_linear(F.gelu(_qwen_vis_linear(h2, fc1_w, fc1_b), approximate=act_approximate), fc2_w, fc2_b)
    return hidden_states + mlp_out


_COMPILED_QWEN3_DECODER_LAYER = None
_COMPILED_QWEN3_DECODER_LAYER_GQA = None
_COMPILED_QWEN3_VISION_BLOCK = None
_COMPILED_QWEN3_MAX_AUTOTUNE_INSTALLED = False


def _configure_fast_bf16_mm_autotune():
    """Narrow Inductor Triton GEMM autotune to the 2 optimal A100 BF16 128x128 tiles (+ cuBLAS)
    and make Inductor autotune benchmarking 100% RNG-transparent.

    Cuts cold max-autotune compilation time by ~8x while preserving full wave-quantization &
    epilogue-fusion gains (strictly BF16 with FP32 accumulation, ALLOW_TF32=False).
    """
    global _COMPILED_QWEN3_MAX_AUTOTUNE_INSTALLED
    if _COMPILED_QWEN3_MAX_AUTOTUNE_INSTALLED:
        return
    try:
        import functools
        import torch._inductor.compile_fx  # noqa: F401
        import torch._inductor.kernel.mm as km
        import torch._inductor.kernel.mm_common as mmc
        import torch._inductor.select_algorithm as sa

        if hasattr(mmc, "filtered_configs") and hasattr(mmc, "mm_configs"):
            fast_cfgs = functools.partial(
                mmc.filtered_configs,
                configs=((128, 128, 64, 3, 4), (128, 128, 32, 3, 4)),
            )
            empty_cfgs = functools.partial(mmc.filtered_configs, configs=())
            mmc.mm_configs = fast_cfgs
            km.mm_configs = fast_cfgs
            if hasattr(mmc, "extra_mm_configs"):
                mmc.extra_mm_configs = empty_cfgs
            if hasattr(km, "extra_mm_configs"):
                km.extra_mm_configs = empty_cfgs

        # Preserve global CPU & CUDA RNG state across Inductor autotune example-tensor generation
        if hasattr(sa, "AlgorithmSelectorCache") and not getattr(
            sa.AlgorithmSelectorCache, "_starvla_rng_guarded", False
        ):
            orig_lookup = sa.AlgorithmSelectorCache.lookup

            def _rng_safe_lookup(self_c, *a, **kw):
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                try:
                    return orig_lookup(self_c, *a, **kw)
                finally:
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None and torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(cuda_rng)

            sa.AlgorithmSelectorCache.lookup = _rng_safe_lookup
            sa.AlgorithmSelectorCache._starvla_rng_guarded = True
    except Exception:
        pass
    _COMPILED_QWEN3_MAX_AUTOTUNE_INSTALLED = True


def _get_compiled_qwen3_fns(use_vis_max_autotune: bool = False):
    global _COMPILED_QWEN3_DECODER_LAYER, _COMPILED_QWEN3_DECODER_LAYER_GQA, _COMPILED_QWEN3_VISION_BLOCK
    if _COMPILED_QWEN3_DECODER_LAYER is None:
        _configure_qwen_cublaslt_linears()
        torch._dynamo.config.cache_size_limit = max(64, getattr(torch._dynamo.config, "cache_size_limit", 8))
        _COMPILED_QWEN3_DECODER_LAYER = torch.compile(_qwen3_decoder_layer_eager)
        _COMPILED_QWEN3_DECODER_LAYER_GQA = torch.compile(_qwen3_decoder_layer_gqa_eager)
        vis_kw = {}
        if use_vis_max_autotune:
            _configure_fast_bf16_mm_autotune()
            vis_kw["options"] = {
                "max_autotune": True,
                "epilogue_fusion": False,
                "triton.cudagraphs": False,
            }
        _COMPILED_QWEN3_VISION_BLOCK = torch.compile(_qwen3_vision_block_eager, **vis_kw)
    return _COMPILED_QWEN3_DECODER_LAYER, _COMPILED_QWEN3_DECODER_LAYER_GQA, _COMPILED_QWEN3_VISION_BLOCK

logger = initialize_overwatch(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_ACTION_TOKEN_MIN = 151669  # how can we know this range? check how you add fast tokens into VLM
_ACTION_TOKEN_MAX = (
    153716  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
)


def _patch_deepspeed_topkgating_for_qwen_topk() -> None:
    import deepspeed.moe.sharded_moe as ds_moe

    if getattr(ds_moe.topkgating, "_qwen_topk_no_drop_fixed", False):
        return

    def _fixed_topkgating(
        logits: torch.Tensor,
        k: int,
        capacity_factor: float,
        min_capacity: int,
        drop_tokens: bool = True,
        ep_group=None,
        drop_policy: str = "probs",
    ):
        top_gate, top_idx = torch.topk(logits, k=k, dim=1)
        gates = F.softmax(logits, dim=1)
        num_experts = int(gates.shape[1])
        topk_masked_gates = torch.zeros_like(logits).scatter(1, top_idx, top_gate)
        mask = torch.zeros_like(gates, dtype=torch.bool).scatter_(1, top_idx, 1)
        exp_counts = torch.sum(mask, dim=0).detach().to(logits.device)
        me = torch.mean(gates, dim=0)
        ce = torch.mean(mask.float(), dim=0)
        l_aux = torch.mean(me * ce) * num_experts * num_experts / k

        if drop_tokens:
            capacity = ds_moe._capacity(gates, torch.tensor(capacity_factor * k), torch.tensor(min_capacity))
            if drop_policy == "probs":
                _, capacity_indices = torch.topk(topk_masked_gates, k=capacity, dim=0, sorted=False)
                capacity_mask = torch.zeros_like(logits).scatter(0, capacity_indices, 1)
                mask = torch.logical_and(mask, capacity_mask)
                locations = torch.cumsum(mask, dim=0) - 1
            elif drop_policy == "position":
                locations = torch.cumsum(mask, dim=0) - 1
                mask *= torch.lt(locations, capacity)
            else:
                raise ValueError(f"Invalid drop_policy: {drop_policy}")
        else:
            locations = torch.cumsum(mask, dim=0) - 1
            new_capacity = torch.max(exp_counts)
            if ep_group is not None:
                dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=ep_group)
            if ds_moe.groups._get_expert_model_parallel_world_size() == 1:
                tp = (
                    1
                    if ds_moe.groups.mpu is None
                    else ds_moe.bwc_tensor_model_parallel_world_size(mpu=ds_moe.groups.mpu)
                )
                new_capacity = torch.ceil(new_capacity / tp).mul(tp).to(new_capacity.dtype)
            capacity = new_capacity

        gates_masked = gates * mask
        gates_s = torch.sum(gates_masked, dim=-1, keepdim=True)
        denom_s = torch.clamp(gates_s, min=torch.finfo(gates_masked.dtype).eps)
        gates_masked = gates_masked / denom_s
        locations_sc = ds_moe._one_hot_to_float((locations * mask), capacity)
        combine_weights = torch.einsum("se,sec->sec", gates_masked, locations_sc)
        dispatch_mask = combine_weights.bool()
        return l_aux, combine_weights, dispatch_mask, exp_counts

    _fixed_topkgating._qwen_topk_no_drop_fixed = True
    ds_moe.topkgating = _fixed_topkgating


class _Qwen3VLMoeDeepSpeedExpert(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, hidden_act: str) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * expert_dim, bias=False)
        self.down_proj = nn.Linear(expert_dim, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(up * self.act_fn(gate))


class _Qwen3VLMoeDeepSpeedBlock(nn.Module):
    def __init__(self, original_mlp: nn.Module, text_config, ep_size: int) -> None:
        super().__init__()
        from deepspeed.moe.layer import MoE

        _patch_deepspeed_topkgating_for_qwen_topk()

        self.hidden_size = int(text_config.hidden_size)
        self.num_experts = int(text_config.num_experts)
        self.top_k = int(text_config.num_experts_per_tok)
        self.ep_size = int(ep_size)
        if self.num_experts % self.ep_size != 0:
            raise ValueError(f"num_experts={self.num_experts} must be divisible by moe_ep_size={self.ep_size}")
        self.num_local_experts = self.num_experts // self.ep_size

        template = _Qwen3VLMoeDeepSpeedExpert(
            hidden_size=self.hidden_size,
            expert_dim=int(text_config.moe_intermediate_size),
            hidden_act=text_config.hidden_act,
        )
        self.moe = MoE(
            hidden_size=self.hidden_size,
            expert=template,
            num_experts=self.num_experts,
            ep_size=self.ep_size,
            k=self.top_k,
            capacity_factor=1.0,
            eval_capacity_factor=1.0,
            min_capacity=1,
            drop_tokens=False,
            use_rts=True,
            use_tutel=False,
        )
        self._load_qwen_weights(original_mlp)

    def _ep_rank(self) -> int:
        if not dist.is_available() or not dist.is_initialized():
            return 0
        return dist.get_rank() % self.ep_size

    def _load_qwen_weights(self, original_mlp: nn.Module) -> None:
        ep_rank = self._ep_rank()
        expert_start = ep_rank * self.num_local_experts
        local_experts = self.moe.deepspeed_moe.experts.deepspeed_experts
        with torch.no_grad():
            self.moe.deepspeed_moe.gate.wg.weight.copy_(original_mlp.gate.weight)
            for local_idx, expert in enumerate(local_experts):
                global_idx = expert_start + local_idx
                expert.gate_up_proj.weight.copy_(original_mlp.experts.gate_up_proj[global_idx].transpose(0, 1))
                expert.down_proj.weight.copy_(original_mlp.experts.down_proj[global_idx].transpose(0, 1))

    def forward(self, hidden_states: torch.Tensor):
        output, _aux_loss, _exp_counts = self.moe(hidden_states)
        return output, None


def _enable_qwen3_vl_moe_deepspeed_ep(model: nn.Module, base_config, ep_size: int) -> None:
    if ep_size <= 1:
        return
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("framework.qwenvl.moe_ep_size > 1 requires torch.distributed to be initialized")
    if getattr(base_config, "model_type", "") != "qwen3_vl_moe":
        raise ValueError("framework.qwenvl.moe_ep_size is only valid for Qwen3-VL MoE checkpoints")

    text_config = getattr(base_config, "text_config", None)
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(language_model, "layers", None)
    if text_config is None or layers is None:
        raise RuntimeError("Unable to locate Qwen3-VL-MoE text layers for DeepSpeed MoE EP")

    replaced = 0
    for layer in layers:
        original_mlp = getattr(layer, "mlp", None)
        experts = getattr(original_mlp, "experts", None)
        if experts is None or not hasattr(experts, "gate_up_proj") or not hasattr(experts, "down_proj"):
            continue
        layer.mlp = _Qwen3VLMoeDeepSpeedBlock(original_mlp, text_config, ep_size)
        replaced += 1

    if replaced == 0:
        raise RuntimeError("No Qwen3-VL-MoE sparse MLP layers were replaced")
    model.config.text_config.moe_ep_size = ep_size
    if dist.get_rank() == 0:
        print(
            f"[QWen3] DeepSpeed MoE EP enabled: ep_size={ep_size}, replaced_layers={replaced}, "
            f"num_experts={text_config.num_experts}, top_k={text_config.num_experts_per_tok}",
            flush=True,
        )


class _QWen3_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3-VL (Qwen3VLForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct

        """
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        if os.environ.get("OPT_QWEN_FLASH_ATTN", "0") != "1":
            attn_implementation = "sdpa"
        # Fallback to sdpa if flash_attention_2 is requested but flash_attn is not installed
        if attn_implementation == "flash_attention_2":
            if not has_flash_attn():
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"

        # Pick dense vs MoE class from the base model config. Qwen3-VL-30B-A3B
        # (and other *-A*B MoE variants) report model_type == "qwen3_vl_moe";
        # loading them with the dense Qwen3VLForConditionalGeneration silently
        # drops the MoE expert weights and randomly re-initializes the MLP layers.
        _base_cfg = AutoConfig.from_pretrained(model_id)
        if getattr(_base_cfg, "model_type", "") == "qwen3_vl_moe":
            if Qwen3VLMoeForConditionalGeneration is None:
                raise ImportError(
                    "Qwen3VLMoeForConditionalGeneration is not available in the installed `transformers` version. "
                    f"Original import error: {_QWEN3_MOE_IMPORT_ERROR}"
                )
            _vlm_cls = Qwen3VLMoeForConditionalGeneration
        else:
            _vlm_cls = Qwen3VLForConditionalGeneration
        model = _vlm_cls.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,  # allow tokenizer or embedding resize compatibility
        )
        moe_ep_size = int(qwenvl_config.get("moe_ep_size", 1) or 1)
        if moe_ep_size > 1:
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                _enable_qwen3_vl_moe_deepspeed_ep(model, _base_cfg, moe_ep_size)
            else:
                print(
                    f"[QWen3] moe_ep_size={moe_ep_size} requested but distributed is not initialized; "
                    "using materialized HF MoE weights for single-process inference.",
                    flush=True,
                )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor
        self.config = config

        enable_grad_ckpt = bool(getattr(getattr(config, "trainer", object()), "gradient_checkpointing", False)) or bool(
            qwenvl_config.get("enable_gradient_checkpointing", False)
        )
        if enable_grad_ckpt:
            try:
                self.model.config.use_cache = False
                if hasattr(self.model, "gradient_checkpointing_enable"):
                    self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
                    self.model.model.language_model.gradient_checkpointing = True
                print("[QWen3] gradient_checkpointing ENABLED (use_reentrant=False)", flush=True)
            except Exception as e:
                print(f"[QWen3] failed to enable gradient_checkpointing: {e}", flush=True)

        # alin qwen3 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # only for fast base model
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

        self._opt_skip_lm_head = os.environ.get("OPT_QWEN_SKIP_LM_HEAD", "0") == "1"
        self._opt_no_cache = os.environ.get("OPT_QWEN_NO_CACHE", "0") == "1"
        self._opt_fast_inputs = os.environ.get("OPT_FAST_QWEN_INPUTS", "0") == "1"
        self._opt_fast_pos = os.environ.get("OPT_FAST_QWEN_POS", "0") == "1"
        self._opt_qwen_compile = os.environ.get("OPT_QWEN_COMPILE", "0") == "1"
        self._opt_pad_mult = int(os.environ.get("OPT_QWEN_PAD_MULT", "0") or "0")
        self._opt_right_pad = os.environ.get("OPT_QWEN_RIGHT_PAD", "0") == "1"
        self._opt_max_autotune = os.environ.get("OPT_QWEN_MAX_AUTOTUNE", "0") == "1"
        self._opt_vis_cudagraph = os.environ.get("OPT_VIS_CUDAGRAPH", "0") == "1"
        self._opt_llm_cudagraph = os.environ.get("OPT_LLM_CUDAGRAPH", "0") == "1"
        self._opt_qwen_fast_forward = os.environ.get("OPT_QWEN_FAST_FORWARD", "0") == "1"
        self._opt_stacked_hs = os.environ.get("OPT_FAST_PROJECTORS_V2", "0") == "1"
        self._want_stacked_hs = False
        self._vis_cg_runner = None
        self._llm_cg_runner = None
        self._on_vis_bwd_launched = None
        self._staged_cpu_lock = threading.Lock()
        self._staged_cpu_cache = {}
        if self._opt_vis_cudagraph or self._opt_llm_cudagraph:
            from starVLA.model.modules.cudagraph_runner import StaticModuleCUDAGraph
            if self._opt_vis_cudagraph:
                self._vis_cg_runner = StaticModuleCUDAGraph(max_entries=8, warmup_calls=0)
            if self._opt_llm_cudagraph:
                self._llm_cg_runner = StaticModuleCUDAGraph(max_entries=8, warmup_calls=0)
        if self._opt_fast_pos:
            self._install_fast_vision_pos_cache()
        if self._opt_qwen_compile:
            self._install_compiled_qwen3_blocks()

    def _install_compiled_qwen3_blocks(self):
        """Install single-graph shared torch.compile paths for Qwen3-VL Vision and LLM blocks.

        Using one shared compiled functional implementation across all 24 Vision blocks and one
        across all 36 LLM layers cuts cold compilation time by ~10x while preserving every
        ``nn.Parameter`` object, name, shape, dtype, checkpoint compatibility, and inference fallback.
        """
        compiled_llm_fn, compiled_llm_gqa_fn, compiled_vis_fn = _get_compiled_qwen3_fns(
            use_vis_max_autotune=self._opt_max_autotune
        )

        # 1. Patch LLM decoder layers (for SDPA without KV cache or attention output)
        lm = getattr(getattr(self.model, "model", None), "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            for layer in lm.layers:
                if getattr(layer, "_starvla_compiled", False):
                    continue
                sa = layer.self_attn
                if (
                    getattr(sa.config, "attention_bias", False)
                    or getattr(sa.config, "attention_dropout", 0.0) != 0.0
                    or sa.config._attn_implementation != "sdpa"
                    or getattr(sa.config, "hidden_act", "silu") != "silu"
                ):
                    continue
                layer._starvla_orig_forward = layer.forward
                nh = int(sa.config.num_attention_heads)
                nkvh = int(sa.config.num_key_value_heads)
                hd = int(sa.head_dim)
                sc = float(sa.scaling)
                eps = float(layer.input_layernorm.variance_epsilon)

                def _make_llm_fwd(_lm, _nh, _nkvh, _hd, _sc, _eps):
                    def _fwd(
                        self_l,
                        hidden_states,
                        attention_mask=None,
                        position_ids=None,
                        past_key_values=None,
                        output_attentions=False,
                        use_cache=False,
                        cache_position=None,
                        position_embeddings=None,
                        **kw,
                    ):
                        if (
                            past_key_values is not None
                            or output_attentions
                            or position_embeddings is None
                            or hidden_states.device.type != "cuda"
                        ):
                            return self_l._starvla_orig_forward(
                                hidden_states,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                past_key_values=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                                **kw,
                            )
                        cos, sin = position_embeddings
                        if attention_mask is None or getattr(_lm, "_starvla_force_causal_no_mask", False):
                            return compiled_llm_gqa_fn(
                                hidden_states,
                                cos,
                                sin,
                                self_l.input_layernorm.weight,
                                self_l.post_attention_layernorm.weight,
                                _eps,
                                self_l.self_attn.q_proj.weight,
                                self_l.self_attn.k_proj.weight,
                                self_l.self_attn.v_proj.weight,
                                self_l.self_attn.o_proj.weight,
                                self_l.self_attn.q_norm.weight,
                                self_l.self_attn.k_norm.weight,
                                self_l.mlp.gate_proj.weight,
                                self_l.mlp.up_proj.weight,
                                self_l.mlp.down_proj.weight,
                                _nh,
                                _nkvh,
                                _hd,
                                _sc,
                            )
                        return compiled_llm_fn(
                            hidden_states,
                            attention_mask,
                            cos,
                            sin,
                            self_l.input_layernorm.weight,
                            self_l.post_attention_layernorm.weight,
                            _eps,
                            self_l.self_attn.q_proj.weight,
                            self_l.self_attn.k_proj.weight,
                            self_l.self_attn.v_proj.weight,
                            self_l.self_attn.o_proj.weight,
                            self_l.self_attn.q_norm.weight,
                            self_l.self_attn.k_norm.weight,
                            self_l.mlp.gate_proj.weight,
                            self_l.mlp.up_proj.weight,
                            self_l.mlp.down_proj.weight,
                            _nh,
                            _nkvh,
                            _hd,
                            _sc,
                        )

                    return _fwd

                compiled_bound = types.MethodType(_make_llm_fwd(lm, nh, nkvh, hd, sc, eps), layer)
                layer._starvla_compiled_fwd = compiled_bound
                layer.forward = compiled_bound
                layer._starvla_compiled = True

        # 2. Patch Vision blocks (batched SDPA + compiled block when all image grids are uniform)
        visual = getattr(getattr(self.model, "model", None), "visual", None)
        if visual is not None and hasattr(visual, "blocks"):
            act_name = getattr(visual.config, "hidden_act", "gelu_pytorch_tanh")
            act_approx = "tanh" if "tanh" in str(act_name) else "none"
            for blk in visual.blocks:
                if getattr(blk, "_starvla_compiled", False):
                    continue
                blk._starvla_orig_forward = blk.forward
                v_nh = int(blk.attn.num_heads)
                v_hd = int(blk.attn.head_dim)

                def _make_vis_fwd(_vis, _nh, _hd, _approx):
                    def _fwd(self_b, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kw):
                        uni = getattr(_vis, "_starvla_uniform_chunks", None)
                        if (
                            uni is not None
                            and position_embeddings is not None
                            and hidden_states.device.type == "cuda"
                            and cu_seqlens.shape[0] - 1 == uni[0]
                            and hidden_states.shape[0] == uni[0] * uni[1]
                        ):
                            cos, sin = position_embeddings
                            return compiled_vis_fn(
                                hidden_states,
                                cos,
                                sin,
                                uni[0],
                                uni[1],
                                _nh,
                                _hd,
                                self_b.norm1.weight,
                                self_b.norm1.bias,
                                self_b.norm2.weight,
                                self_b.norm2.bias,
                                self_b.attn.qkv.weight,
                                self_b.attn.qkv.bias,
                                self_b.attn.proj.weight,
                                self_b.attn.proj.bias,
                                self_b.mlp.linear_fc1.weight,
                                self_b.mlp.linear_fc1.bias,
                                self_b.mlp.linear_fc2.weight,
                                self_b.mlp.linear_fc2.bias,
                                _approx,
                            )
                        return self_b._starvla_orig_forward(
                            hidden_states,
                            cu_seqlens=cu_seqlens,
                            rotary_pos_emb=rotary_pos_emb,
                            position_embeddings=position_embeddings,
                            **kw,
                        )

                    return _fwd

                blk.forward = types.MethodType(_make_vis_fwd(visual, v_nh, v_hd, act_approx), blk)
                blk._starvla_compiled = True

    def _install_fast_vision_pos_cache(self):
        """Cache deterministic grid-only index/weight/rotary tables in Qwen3VLVisionModel.

        Trainable ``pos_embed.weight`` is still indexed and multiplied on every forward so
        gradients into ``pos_embed.weight`` are bitwise identical while eliminating per-step
        Python loops and GPU->CPU ``.tolist()`` / ``.item()`` syncs.
        """
        visual = getattr(getattr(self.model, "model", None), "visual", None)
        if visual is None or getattr(visual, "_starvla_pos_cached", False):
            return

        orig_rot_pos_emb = visual.rot_pos_emb
        pos_interp_cache = {}
        rot_cache = {}
        visual._starvla_last_grid_meta = None

        def _get_grid_key(grid_thw: torch.Tensor):
            meta = visual._starvla_last_grid_meta
            if meta is not None and meta[0] == grid_thw.data_ptr() and meta[1] == tuple(grid_thw.shape):
                return meta[2]
            return tuple(map(tuple, grid_thw.tolist()))

        def _fast_pos_embed_interpolate(grid_thw: torch.Tensor):
            thw_key = _get_grid_key(grid_thw)
            dev = visual.pos_embed.weight.device
            w_dtype = visual.pos_embed.weight.dtype
            cache_key = (thw_key, dev, w_dtype)
            cached = pos_interp_cache.get(cache_key)
            if cached is None:
                grid_ts = [g[0] for g in thw_key]
                grid_hs = [g[1] for g in thw_key]
                grid_ws = [g[2] for g in thw_key]
                num_grid = visual.num_grid_per_side
                merge_size = visual.config.spatial_merge_size

                idx_list = [[] for _ in range(4)]
                weight_list = [[] for _ in range(4)]
                for t, h, w in zip(grid_ts, grid_hs, grid_ws):
                    h_idxs = torch.linspace(0, num_grid - 1, h)
                    w_idxs = torch.linspace(0, num_grid - 1, w)
                    h_idxs_floor = h_idxs.int()
                    w_idxs_floor = w_idxs.int()
                    h_idxs_ceil = (h_idxs.int() + 1).clip(max=num_grid - 1)
                    w_idxs_ceil = (w_idxs.int() + 1).clip(max=num_grid - 1)
                    dh = h_idxs - h_idxs_floor
                    dw = w_idxs - w_idxs_floor
                    base_h = h_idxs_floor * num_grid
                    base_h_ceil = h_idxs_ceil * num_grid
                    indices = [
                        (base_h[None].T + w_idxs_floor[None]).flatten(),
                        (base_h[None].T + w_idxs_ceil[None]).flatten(),
                        (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                        (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
                    ]
                    weights = [
                        ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                        ((1 - dh)[None].T * dw[None]).flatten(),
                        (dh[None].T * (1 - dw)[None]).flatten(),
                        (dh[None].T * dw[None]).flatten(),
                    ]
                    # Apply repeat(t) + merge-block permute directly to indices & weights
                    for i in range(4):
                        idx_i = indices[i].repeat(t).view(
                            t, h // merge_size, merge_size, w // merge_size, merge_size
                        ).permute(0, 1, 3, 2, 4).reshape(-1)
                        w_i = weights[i].repeat(t).view(
                            t, h // merge_size, merge_size, w // merge_size, merge_size
                        ).permute(0, 1, 3, 2, 4).reshape(-1)
                        idx_list[i].append(idx_i)
                        weight_list[i].append(w_i)

                idx_tensor = torch.stack([torch.cat(x, dim=0) for x in idx_list], dim=0).to(
                    device=dev, dtype=torch.long
                )
                weight_tensor = (
                    torch.stack([torch.cat(x, dim=0) for x in weight_list], dim=0)
                    .to(device=dev, dtype=w_dtype)
                    .unsqueeze(-1)
                )
                cached = (idx_tensor, weight_tensor)
                if len(pos_interp_cache) < 32:
                    pos_interp_cache[cache_key] = cached

            idx_tensor, weight_tensor = cached
            pos_embeds = visual.pos_embed(idx_tensor) * weight_tensor
            return pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        def _fast_rot_pos_emb(grid_thw: torch.Tensor):
            thw_key = _get_grid_key(grid_thw)
            dev = visual.rotary_pos_emb.inv_freq.device
            cache_key = (thw_key, dev)
            cached = rot_cache.get(cache_key)
            if cached is None:
                cached = orig_rot_pos_emb(grid_thw).detach()
                if len(rot_cache) < 32:
                    rot_cache[cache_key] = cached
            return cached

        visual.fast_pos_embed_interpolate = _fast_pos_embed_interpolate
        visual.rot_pos_emb = _fast_rot_pos_emb

        # Cache (cu_seqlens, (cos, sin)) per (thw_key, dev) to eliminate repeat_interleave syncs
        if hasattr(visual, "deepstack_visual_indexes") and hasattr(visual, "deepstack_merger_list"):
            vis_aux_cache = {}
            ds_idx_map = {int(idx): pos for pos, idx in enumerate(visual.deepstack_visual_indexes)}

            def _fast_visual_forward(self_v, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kw):
                thw_key = _get_grid_key(grid_thw)
                dev = hidden_states.device
                aux_key = (thw_key, dev)
                cached_aux = vis_aux_cache.get(aux_key)
                if cached_aux is None:
                    rotary_pos_emb = self_v.rot_pos_emb(grid_thw)
                    seq_len_v = hidden_states.size(0)
                    rotary_pos_emb = rotary_pos_emb.reshape(seq_len_v, -1)
                    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
                    pos_emb = (emb.cos().detach(), emb.sin().detach())
                    cu_vals = [0]
                    acc = 0
                    for t_i, h_i, w_i in thw_key:
                        step = h_i * w_i
                        for _ in range(t_i):
                            acc += step
                            cu_vals.append(acc)
                    cu_seqlens = torch.tensor(cu_vals, dtype=torch.int32, device=dev)
                    cached_aux = (cu_seqlens, pos_emb)
                    if len(vis_aux_cache) < 32:
                        vis_aux_cache[aux_key] = cached_aux
                cu_seqlens, position_embeddings = cached_aux

                def _vis_body(pv_in):
                    h_v = self_v.patch_embed(pv_in)
                    pos_embeds = self_v.fast_pos_embed_interpolate(grid_thw)
                    h_v = (h_v + pos_embeds).reshape(h_v.size(0), -1)
                    ds_list = []
                    for layer_num, blk in enumerate(self_v.blocks):
                        h_v = blk(
                            h_v,
                            cu_seqlens=cu_seqlens,
                            position_embeddings=position_embeddings,
                            **kw,
                        )
                        ds_pos = ds_idx_map.get(layer_num)
                        if ds_pos is not None:
                            ds_list.append(self_v.deepstack_merger_list[ds_pos](h_v))
                    h_v = self_v.merger(h_v)
                    return (h_v, *ds_list)

                if (
                    self._vis_cg_runner is not None
                    and torch.is_grad_enabled()
                    and not kw
                    and hidden_states.device.type == "cuda"
                    and getattr(self_v, "_starvla_uniform_chunks", None) is not None
                ):
                    vis_params = getattr(self_v, "_starvla_cached_cg_params", None)
                    if vis_params is None:
                        vis_params = tuple(p for p in self_v.parameters() if p.requires_grad)
                        self_v._starvla_cached_cg_params = vis_params
                    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    cg_key = (tuple(hidden_states.shape), hidden_states.dtype, thw_key, dev_idx)
                    outs = self._vis_cg_runner.run(
                        cg_key,
                        _vis_body,
                        (hidden_states,),
                        vis_params,
                        post_bwd_launch_fn=self._on_vis_bwd_launched,
                    )
                    return outs[0], list(outs[1:])

                outs = _vis_body(hidden_states)
                return outs[0], list(outs[1:])

            visual.forward = types.MethodType(_fast_visual_forward, visual)

        # Sync-free Qwen3VLModel helpers (get_image_features, get_placeholder_mask) & LanguageModel (_deepstack_process, 4D SDPA mask)
        qwen_model = getattr(self.model, "model", None)
        lm = getattr(qwen_model, "language_model", None)
        if qwen_model is not None and hasattr(qwen_model, "get_image_features"):
            merge_sq = int(visual.spatial_merge_size) ** 2

            def _fast_get_image_features(self_m, pixel_values: torch.FloatTensor, image_grid_thw=None):
                pixel_values = pixel_values.type(self_m.visual.dtype)
                image_embeds, deepstack_image_embeds = self_m.visual(pixel_values, grid_thw=image_grid_thw)
                thw_key = _get_grid_key(image_grid_thw)
                split_sizes = [(g[0] * g[1] * g[2]) // merge_sq for g in thw_key]
                image_embeds = torch.split(image_embeds, split_sizes)
                return image_embeds, deepstack_image_embeds

            qwen_model.get_image_features = types.MethodType(_fast_get_image_features, qwen_model)

        if qwen_model is not None and hasattr(qwen_model, "get_placeholder_mask") and lm is not None:
            orig_get_placeholder_mask = qwen_model.get_placeholder_mask
            img_tok_id = int(qwen_model.config.image_token_id)

            def _fast_get_placeholder_mask(self_m, input_ids, inputs_embeds, image_features=None, video_features=None):
                meta = getattr(self_m, "_starvla_last_vis_meta", None)
                if (
                    input_ids is not None
                    and video_features is None
                    and image_features is not None
                    and meta is not None
                    and meta[0] == input_ids.data_ptr()
                    and meta[1] == tuple(input_ids.shape)
                    and meta[2] == image_features.shape[0]
                ):
                    m2d = input_ids == img_tok_id
                    lm._starvla_active_vis_idx = (m2d.data_ptr(), tuple(m2d.shape), meta[3])
                    special_image_mask = m2d.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                    return special_image_mask, None
                lm._starvla_active_vis_idx = None
                return orig_get_placeholder_mask(
                    input_ids,
                    inputs_embeds=inputs_embeds,
                    image_features=image_features,
                    video_features=video_features,
                )

            qwen_model.get_placeholder_mask = types.MethodType(_fast_get_placeholder_mask, qwen_model)

        if lm is not None and hasattr(lm, "_deepstack_process"):
            orig_deepstack = lm._deepstack_process

            def _fast_deepstack_process(self_lm, hidden_states, visual_pos_masks, visual_embeds):
                active = getattr(self_lm, "_starvla_active_vis_idx", None)
                if (
                    active is not None
                    and active[0] == visual_pos_masks.data_ptr()
                    and active[1] == tuple(visual_pos_masks.shape)
                    and visual_embeds.shape[0] == active[2].shape[0]
                    and hidden_states.is_contiguous()
                ):
                    flat_idx = active[2]
                    dim = hidden_states.shape[-1]
                    v_emb = visual_embeds.to(hidden_states.device, hidden_states.dtype)
                    # Must mutate in-place to match HF's hidden_states[mask, :] = ... semantics
                    # so @check_model_inputs output_hidden_states hooks observe deepstack additions.
                    hidden_states.view(-1, dim).index_add_(0, flat_idx, v_emb)
                    return hidden_states
                return orig_deepstack(hidden_states, visual_pos_masks, visual_embeds)

            lm._deepstack_process = types.MethodType(_fast_deepstack_process, lm)

        if lm is not None and getattr(lm.config, "_attn_implementation", None) == "sdpa":
            orig_lm_forward = lm.forward
            causal_tril_cache = {}
            dummy_4d_cache = {}

            def _fast_lm_forward(
                self_lm,
                input_ids=None,
                attention_mask=None,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=None,
                use_cache=None,
                cache_position=None,
                visual_pos_masks=None,
                deepstack_visual_embeds=None,
                **kw,
            ):
                force_no_mask = False
                if (
                    attention_mask is not None
                    and isinstance(attention_mask, torch.Tensor)
                    and attention_mask.ndim == 2
                    and past_key_values is None
                    and not use_cache
                    and inputs_embeds is not None
                    and inputs_embeds.device.type == "cuda"
                    and attention_mask.shape[1] == inputs_embeds.shape[1]
                ):
                    rp_meta = getattr(self_lm, "_starvla_right_pad_mask", None)
                    if (
                        self._opt_right_pad
                        and self._opt_qwen_compile
                        and rp_meta is not None
                        and rp_meta[0] == attention_mask.data_ptr()
                        and rp_meta[1] == tuple(attention_mask.shape)
                    ):
                        # Right-padded causal attention is mathematically identical to unmasked
                        # is_causal=True for all valid tokens. Pass a tiny 4D sentinel so HF's
                        # create_causal_mask skips allocating a [B,1,S,S] mask, and signal our
                        # compiled GQA decoder layers to invoke native FlashAttention-2 directly.
                        dev = attention_mask.device
                        d4 = dummy_4d_cache.get(dev)
                        if d4 is None:
                            d4 = torch.ones((1, 1, 1, 1), device=dev, dtype=torch.bool)
                            dummy_4d_cache[dev] = d4
                        attention_mask = d4
                        force_no_mask = True
                    else:
                        s_len = attention_mask.shape[1]
                        dev = attention_mask.device
                        tril = causal_tril_cache.get((s_len, dev))
                        if tril is None:
                            tril = torch.tril(torch.ones((s_len, s_len), device=dev, dtype=torch.bool))
                            if len(causal_tril_cache) < 32:
                                causal_tril_cache[(s_len, dev)] = tril
                        attention_mask = tril.unsqueeze(0).unsqueeze(0) & attention_mask.bool()[:, None, None, :]
                self_lm._starvla_force_causal_no_mask = force_no_mask
                try:
                    # Whole-LLM CUDA Graph fast path (right-padded causal training without KV cache)
                    if (
                        force_no_mask
                        and self._llm_cg_runner is not None
                        and torch.is_grad_enabled()
                        and inputs_embeds is not None
                        and position_ids is not None
                        and past_key_values is None
                        and not use_cache
                        and not kw.get("output_attentions", False)
                        and kw.get("return_dict", True) is not False
                    ):
                        direct_vis_idx = getattr(self_lm, "_starvla_direct_vis_idx", None)
                        active = getattr(self_lm, "_starvla_active_vis_idx", None)
                        has_ds_direct = (
                            deepstack_visual_embeds is not None
                            and len(deepstack_visual_embeds) > 0
                            and direct_vis_idx is not None
                        )
                        has_ds = has_ds_direct or (
                            deepstack_visual_embeds is not None
                            and len(deepstack_visual_embeds) > 0
                            and visual_pos_masks is not None
                            and active is not None
                            and active[0] == visual_pos_masks.data_ptr()
                            and active[1] == tuple(visual_pos_masks.shape)
                        )
                        ds_ok = (deepstack_visual_embeds is None) or has_ds
                        if ds_ok:
                            from transformers.modeling_outputs import BaseModelOutputWithPast

                            pos_3d = position_ids[1:] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else (
                                position_ids[None, ...].expand(3, position_ids.shape[0], -1).contiguous()
                                if position_ids.ndim == 2
                                else position_ids
                            )
                            ds_list = list(deepstack_visual_embeds) if has_ds else []
                            n_ds = len(ds_list)
                            dyn = [inputs_embeds, pos_3d]
                            if has_ds:
                                dyn.append(direct_vis_idx if has_ds_direct else active[2])
                                dyn.extend(ds_list)

                            dev = inputs_embeds.device
                            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                            out_hs = bool(kw.get("output_hidden_states", getattr(self_lm.config, "output_hidden_states", False)))
                            use_stacked_hs = bool(out_hs and self._opt_stacked_hs and self._want_stacked_hs)
                            lm_params = getattr(self_lm, "_starvla_cached_cg_params", None)
                            if lm_params is None:
                                lm_params = tuple(p for p in self_lm.layers.parameters() if p.requires_grad)
                                self_lm._starvla_cached_cg_params = lm_params
                            cg_key = (
                                tuple(inputs_embeds.shape),
                                inputs_embeds.dtype,
                                tuple(pos_3d.shape),
                                pos_3d.dtype,
                                n_ds,
                                tuple(ds_list[0].shape) if n_ds > 0 else None,
                                ds_list[0].dtype if n_ds > 0 else None,
                                out_hs,
                                use_stacked_hs,
                                dev_idx,
                            )

                            def _lm_body(*d_args):
                                h_l = d_args[0]
                                p_l = d_args[1]
                                flat_l = d_args[2] if n_ds > 0 else None
                                ds_l = d_args[3:] if n_ds > 0 else ()
                                pos_embs = self_lm.rotary_emb(h_l, p_l)
                                layer_outs = [] if out_hs else None
                                for l_idx, layer in enumerate(self_lm.layers):
                                    # Call _starvla_compiled_fwd directly to bypass @check_model_inputs
                                    # monkey-patched hooks during CUDA graph warmup/capture.
                                    layer_fn = getattr(layer, "_starvla_compiled_fwd", layer)
                                    h_l = layer_fn(h_l, position_embeddings=pos_embs)
                                    if isinstance(h_l, tuple):
                                        h_l = h_l[0]
                                    if l_idx < n_ds:
                                        dim_l = h_l.shape[-1]
                                        v_e = ds_l[l_idx].to(h_l.dtype)
                                        h_l = h_l.reshape(-1, dim_l).index_add(0, flat_l, v_e).view_as(h_l)
                                    if out_hs:
                                        layer_outs.append(h_l)
                                if use_stacked_hs:
                                    return torch.stack(layer_outs, dim=0)
                                if out_hs:
                                    return tuple(layer_outs)
                                return h_l

                            def _cap_enter():
                                prev = getattr(self_lm, "_starvla_force_causal_no_mask", False)
                                self_lm._starvla_force_causal_no_mask = True
                                return prev

                            def _cap_exit(prev):
                                self_lm._starvla_force_causal_no_mask = prev
                                return None

                            res = self._llm_cg_runner.run(
                                cg_key,
                                _lm_body,
                                dyn,
                                lm_params,
                                capture_enter_fn=_cap_enter,
                                capture_exit_fn=_cap_exit,
                            )
                            if use_stacked_hs:
                                last_h = self_lm.norm(res[-1])
                                self_lm._starvla_last_cg_stacked_hs = res
                                self_lm._starvla_last_cg_hidden_states = (inputs_embeds, *res.unbind(0))
                                self_lm._starvla_last_cg_model_hidden_states = (
                                    inputs_embeds,
                                    *res[:-1].unbind(0),
                                    last_h,
                                )
                                return BaseModelOutputWithPast(
                                    last_hidden_state=last_h,
                                    hidden_states=self_lm._starvla_last_cg_model_hidden_states,
                                )
                            if out_hs:
                                # Run final norm outside the CUDA graph so norm.weight remains unused
                                # when logits are unused (matching HF Qwen3VLForConditionalGeneration,
                                # whose @check_model_inputs returns un-normed layer_outs[-1] in hidden_states[-1]).
                                last_h = self_lm.norm(res[-1])
                                self_lm._starvla_last_cg_stacked_hs = None
                                self_lm._starvla_last_cg_hidden_states = (inputs_embeds, *res)
                                self_lm._starvla_last_cg_model_hidden_states = (inputs_embeds, *res[:-1], last_h)
                                return BaseModelOutputWithPast(
                                    last_hidden_state=last_h,
                                    hidden_states=(inputs_embeds, *res[:-1], last_h),
                                )
                            return BaseModelOutputWithPast(last_hidden_state=self_lm.norm(res))

                    return orig_lm_forward(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        inputs_embeds=inputs_embeds,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        visual_pos_masks=visual_pos_masks,
                        deepstack_visual_embeds=deepstack_visual_embeds,
                        **kw,
                    )
                finally:
                    self_lm._starvla_force_causal_no_mask = False

            lm.forward = types.MethodType(_fast_lm_forward, lm)

            if qwen_model is not None and self._opt_llm_cudagraph:
                orig_qwen_model_forward = qwen_model.forward

                def _fast_qwen_model_forward(self_m, *args, **kwargs):
                    lm._starvla_last_cg_hidden_states = None
                    lm._starvla_last_cg_model_hidden_states = None
                    out = orig_qwen_model_forward(*args, **kwargs)
                    cg_m_hs = getattr(lm, "_starvla_last_cg_model_hidden_states", None)
                    if cg_m_hs is not None:
                        lm._starvla_last_cg_model_hidden_states = None
                        if hasattr(out, "__setitem__"):
                            out["hidden_states"] = cg_m_hs
                        elif hasattr(out, "hidden_states"):
                            out.hidden_states = cg_m_hs
                    return out

                qwen_model.forward = types.MethodType(_fast_qwen_model_forward, qwen_model)

        visual._starvla_pos_cached = True

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen3-VL backbone.
        """
        if self._opt_no_cache and "use_cache" not in kwargs and kwargs.get("past_key_values") is None:
            kwargs["use_cache"] = False

        if (
            self._opt_skip_lm_head
            and kwargs.get("labels") is None
            and kwargs.get("output_hidden_states", False)
            and "logits_to_keep" not in kwargs
            and not kwargs.get("return_logits", False)
        ):
            kwargs["logits_to_keep"] = slice(0, 0)

        lm = getattr(getattr(self.model, "model", None), "language_model", None) if self._opt_llm_cudagraph else None
        if lm is not None:
            lm._starvla_last_cg_hidden_states = None
            lm._starvla_last_cg_stacked_hs = None

        # Direct fast path bypassing HF @check_model_inputs (74 hook register/remove calls/step),
        # split+cat on image_embeds, and boolean masked_scatter mask allocation.
        if (
            self._opt_qwen_fast_forward
            and self._opt_skip_lm_head
            and self._opt_llm_cudagraph
            and self._opt_right_pad
            and self._opt_qwen_compile
            and lm is not None
            and torch.is_grad_enabled()
            and kwargs.get("labels") is None
            and kwargs.get("past_key_values") is None
            and not kwargs.get("use_cache", False)
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("return_logits", False)
            and kwargs.get("return_dict", True) is not False
            and kwargs.get("inputs_embeds") is None
            and kwargs.get("pixel_values_videos") is None
            and kwargs.get("input_ids") is not None
            and kwargs.get("pixel_values") is not None
            and kwargs.get("image_grid_thw") is not None
            and kwargs.get("position_ids") is not None
            and kwargs.get("attention_mask") is not None
        ):
            qwen_model = self.model.model
            input_ids = kwargs["input_ids"]
            attention_mask = kwargs["attention_mask"]
            meta = getattr(qwen_model, "_starvla_last_vis_meta", None)
            rp_meta = getattr(lm, "_starvla_right_pad_mask", None)
            if (
                meta is not None
                and meta[0] == input_ids.data_ptr()
                and meta[1] == tuple(input_ids.shape)
                and rp_meta is not None
                and rp_meta[0] == attention_mask.data_ptr()
                and rp_meta[1] == tuple(attention_mask.shape)
            ):
                pixel_values = kwargs["pixel_values"]
                image_grid_thw = kwargs["image_grid_thw"]
                position_ids = kwargs["position_ids"]
                output_hidden_states = bool(kwargs.get("output_hidden_states", False))
                flat_vis_idx = meta[3]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    inputs_embeds = lm.embed_tokens(input_ids)
                    pv = pixel_values.type(qwen_model.visual.dtype)
                    image_embeds, deepstack_image_embeds = qwen_model.visual(pv, grid_thw=image_grid_thw)
                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    dim = inputs_embeds.shape[-1]
                    inputs_embeds = (
                        inputs_embeds.reshape(-1, dim)
                        .index_copy(0, flat_vis_idx, image_embeds)
                        .view_as(inputs_embeds)
                    )
                    lm._starvla_direct_vis_idx = flat_vis_idx
                    try:
                        lm_out = lm(
                            input_ids=None,
                            position_ids=position_ids,
                            attention_mask=attention_mask,
                            past_key_values=None,
                            inputs_embeds=inputs_embeds,
                            use_cache=False,
                            output_attentions=False,
                            output_hidden_states=output_hidden_states,
                            return_dict=True,
                            visual_pos_masks=None,
                            deepstack_visual_embeds=deepstack_image_embeds,
                        )
                    finally:
                        lm._starvla_direct_vis_idx = None

                cg_hs = getattr(lm, "_starvla_last_cg_hidden_states", None)
                lm._starvla_last_cg_hidden_states = None
                cg_stacked = getattr(lm, "_starvla_last_cg_stacked_hs", None)
                lm._starvla_last_cg_stacked_hs = None
                outputs = CausalLMOutputWithPast(
                    logits=None,
                    past_key_values=lm_out.past_key_values,
                    hidden_states=cg_hs if cg_hs is not None else lm_out.hidden_states,
                )
                if cg_stacked is not None:
                    outputs._starvla_stacked_hs = cg_stacked
                return outputs

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        if lm is not None:
            cg_hs = getattr(lm, "_starvla_last_cg_hidden_states", None)
            if cg_hs is not None:
                lm._starvla_last_cg_hidden_states = None
                if hasattr(outputs, "__setitem__"):
                    outputs["hidden_states"] = cg_hs
                elif hasattr(outputs, "hidden_states"):
                    outputs.hidden_states = cg_hs
            cg_stacked = getattr(lm, "_starvla_last_cg_stacked_hs", None)
            if cg_stacked is not None:
                lm._starvla_last_cg_stacked_hs = None
                outputs._starvla_stacked_hs = cg_stacked

        return outputs

    def forward_last_hidden_state(self, **kwargs) -> torch.Tensor:
        """
        Run the base multimodal backbone directly and return only the final hidden state.

        Skips the causal-LM vocabulary head and all-layer hidden-state retention,
        reducing memory overhead for action-token regression (e.g., QwenOFT).
        """
        base_model = getattr(self.model, "model", None)
        if base_model is None:
            outputs = self.forward(**kwargs, output_attentions=False, output_hidden_states=True, return_dict=True)
            return outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = base_model(
                **kwargs,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
                use_cache=False,
            )
        return outputs.last_hidden_state

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def _can_use_fast_inputs(self, images, solutions) -> bool:
        if not self._opt_fast_inputs or solutions is not None or self.model.device.type != "cuda":
            return False
        if not images or not all(isinstance(imgs, (list, tuple)) and len(imgs) > 0 for imgs in images):
            return False
        first_shape = None
        for imgs in images:
            for im in imgs:
                if isinstance(im, Image.Image):
                    if im.mode != "RGB":
                        return False
                    shp = im.size  # (W, H)
                elif isinstance(im, np.ndarray) and im.ndim == 3 and im.shape[2] == 3 and im.dtype == np.uint8:
                    shp = (im.shape[1], im.shape[0])
                else:
                    return False
                if first_shape is None:
                    first_shape = shp
                elif shp != first_shape:
                    return False
        return first_shape is not None

    def _init_ultra_fast_inputs_meta(self):
        """Lazily verify and cache metadata for direct GPU image preprocessing + pre-tokenized visual prefix."""
        if hasattr(self, "_ultra_inputs_ok"):
            return self._ultra_inputs_ok
        self._ultra_inputs_ok = False
        if _TVF is None or _qwen_smart_resize is None:
            return False
        ip = getattr(self.processor, "image_processor", None)
        tok = getattr(self.processor, "tokenizer", None)
        if ip is None or tok is None or getattr(tok, "padding_side", None) != "left":
            return False
        if not (getattr(ip, "do_resize", False) and getattr(ip, "do_rescale", False) and getattr(ip, "do_normalize", False)):
            return False
        resample = getattr(ip, "resample", None)
        if resample not in (3, getattr(Image, "BICUBIC", 3), getattr(getattr(Image, "Resampling", None), "BICUBIC", 3)):
            return False
        try:
            probe_msg = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hello"}]}]]
            probe_text = self.processor.apply_chat_template(probe_msg, tokenize=False, add_generation_prompt=True)[0]
            im_start_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
            vis_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
            vis_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
            img_tok_id = tok.convert_tokens_to_ids(self.processor.image_token)
            suffix_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            hello_ids = tok.encode("hello", add_special_tokens=False)
            expected_ids = tok(probe_text, return_tensors=None)["input_ids"]
            built_ids = im_start_ids + [vis_start_id, img_tok_id, vis_end_id] + hello_ids + suffix_ids
            if expected_ids != built_ids or tok.pad_token_id is None:
                return False
            size_cfg = getattr(ip, "size", {}) or {}
            min_px = size_cfg.get("shortest_edge", getattr(ip, "min_pixels", 56 * 56))
            max_px = size_cfg.get("longest_edge", getattr(ip, "max_pixels", 28 * 28 * 1280))
            self._ultra_meta = {
                "patch_size": int(ip.patch_size),
                "temporal_patch_size": int(ip.temporal_patch_size),
                "merge_size": int(ip.merge_size),
                "rescale_factor": float(ip.rescale_factor),
                "image_mean": list(ip.image_mean),
                "image_std": list(ip.image_std),
                "min_pixels": int(min_px),
                "max_pixels": int(max_px),
                "im_start_ids": im_start_ids,
                "vis_start_id": int(vis_start_id),
                "vis_end_id": int(vis_end_id),
                "img_tok_id": int(img_tok_id),
                "suffix_ids": suffix_ids,
                "pad_id": int(tok.pad_token_id),
                "pin_bufs": {},
                "seq_pin_bufs": {},
                "norm_tensors": {},
                "prefix_cache": {},
                "thw_gpu_cache": {},
                "rp_vis_idx_cache": {},
                "arange_cache": {},
            }
            self._ultra_inputs_ok = True
        except Exception:
            self._ultra_inputs_ok = False
        return self._ultra_inputs_ok

    def _stage_cpu_payload_ultra(self, images, instructions, allow_cuda_alloc: bool = True):
        """Pure-CPU staging of image bytes, prompt tokenization, and input/position buffers.

        When called from a background prefetch thread (`allow_cuda_alloc=False`), reuses
        pre-allocated double-buffered pinned CPU buffers without touching CUDA APIs.
        """
        meta = self._ultra_meta
        bsz = len(images)
        n_img = len(images[0])
        n_total = bsz * n_img

        first_im = images[0][0]
        if isinstance(first_im, Image.Image):
            img_w, img_h = first_im.size
        else:
            img_h, img_w = int(first_im.shape[0]), int(first_im.shape[1])

        # 1. Copy raw RGB uint8 pixels into a double-buffered pinned CPU buffer
        pin_key = (n_total, img_h, img_w)
        pin_entry = meta["pin_bufs"].get(pin_key)
        if pin_entry is None:
            if allow_cuda_alloc:
                slots = [
                    torch.empty((n_total, img_h, img_w, 3), dtype=torch.uint8, pin_memory=True)
                    for _ in range(2)
                ]
                pin_entry = [0, slots]
                if len(meta["pin_bufs"]) < 8:
                    meta["pin_bufs"][pin_key] = pin_entry
                pin_buf = slots[0]
                pin_entry[0] = 1
            else:
                pin_buf = torch.empty((n_total, img_h, img_w, 3), dtype=torch.uint8)
        else:
            p_slot = pin_entry[0]
            pin_entry[0] = 1 - p_slot
            pin_buf = pin_entry[1][p_slot]

        if all(isinstance(im, Image.Image) for imgs in images for im in imgs):
            mv = memoryview(pin_buf.numpy().reshape(-1))
            im_bytes = img_h * img_w * 3
            off_b = 0
            for imgs in images:
                for im in imgs:
                    mv[off_b : off_b + im_bytes] = im.tobytes()
                    off_b += im_bytes
        else:
            np_view = pin_buf.numpy()
            idx_i = 0
            for imgs in images:
                for im in imgs:
                    np_view[idx_i] = np.asarray(im, dtype=np.uint8)
                    idx_i += 1

        ps = meta["patch_size"]
        ms = meta["merge_size"]
        res_h, res_w = _qwen_smart_resize(
            img_h, img_w, factor=ps * ms, min_pixels=meta["min_pixels"], max_pixels=meta["max_pixels"]
        )
        grid_t = 1
        grid_h = res_h // ps
        grid_w = res_w // ps
        gh_m = grid_h // ms
        gw_m = grid_w // ms

        # 2. Tokenize ONLY short text prompts (skipping hundreds of image_pad tokens per sample)
        has_cot = "CoT_prompt" in self.config.datasets.vla_data
        if has_cot:
            cot_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
            prompts = [cot_prompt.replace("{instruction}", ins) for ins in instructions]
        else:
            prompts = instructions
        text_ids_list = self.processor.tokenizer(prompts, add_special_tokens=False)["input_ids"]

        # 3. Cached visual prefix tokens + exact 3D RoPE prefix positions + local image token offsets
        t_g, h_g, w_g = grid_t, gh_m, gw_m
        tok_per_img = t_g * h_g * w_g
        pref_key = (n_img, t_g, h_g, w_g)
        cached_pref = meta["prefix_cache"].get(pref_key)
        if cached_pref is None:
            im_start_ids = meta["im_start_ids"]
            vs_id = meta["vis_start_id"]
            ve_id = meta["vis_end_id"]
            it_id = meta["img_tok_id"]
            vis_prefix = list(im_start_ids)
            local_vis_offs = []
            for _ in range(n_img):
                vis_prefix.append(vs_id)
                base_off = len(vis_prefix)
                local_vis_offs.extend(range(base_off, base_off + tok_per_img))
                vis_prefix.extend([it_id] * tok_per_img)
                vis_prefix.append(ve_id)
            vis_prefix_t = torch.tensor(vis_prefix, dtype=torch.long)
            local_vis_offs_t = torch.tensor(local_vis_offs, dtype=torch.long)

            prefix_parts = []
            cur = 0
            st_len = len(im_start_ids) + 1
            prefix_parts.append(torch.arange(st_len, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
            cur += st_len
            t_idx = torch.arange(t_g, dtype=torch.long).view(t_g, 1).expand(-1, h_g * w_g).flatten()
            h_idx = torch.arange(h_g, dtype=torch.long).view(1, h_g, 1).expand(t_g, -1, w_g).flatten()
            w_idx = torch.arange(w_g, dtype=torch.long).view(1, 1, w_g).expand(t_g, h_g, -1).flatten()
            img_grid_3 = torch.stack([t_idx, h_idx, w_idx], dim=0)
            img_adv = max(t_g, h_g, w_g)
            for k in range(n_img):
                prefix_parts.append(img_grid_3 + cur)
                cur += img_adv
                if k < n_img - 1:
                    prefix_parts.append(torch.arange(2, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
                    cur += 2
                else:
                    prefix_parts.append(torch.tensor([[cur], [cur], [cur]], dtype=torch.long))
                    cur += 1
            prefix_pos = torch.cat(prefix_parts, dim=1)
            suffix_t = torch.tensor(meta["suffix_ids"], dtype=torch.long)
            cached_pref = (vis_prefix_t, local_vis_offs_t, prefix_pos, cur, suffix_t)
            if len(meta["prefix_cache"]) < 16:
                meta["prefix_cache"][pref_key] = cached_pref
        vis_prefix_t, local_vis_offs_t, prefix_pos, cur_pos, suffix_t = cached_pref
        p_len = vis_prefix_t.shape[0]
        suf_len = suffix_t.shape[0]

        lengths = [p_len + len(tids) + suf_len for tids in text_ids_list]
        max_len = max(lengths)
        if self._opt_pad_mult > 1:
            pad_len = ((max_len + self._opt_pad_mult - 1) // self._opt_pad_mult) * self._opt_pad_mult
        else:
            pad_len = max_len

        seq_pin_key = (bsz, pad_len, self._opt_fast_pos)
        seq_entry = meta["seq_pin_bufs"].get(seq_pin_key)
        if seq_entry is None:
            if allow_cuda_alloc:
                slots = []
                for _ in range(2):
                    ids_p = torch.empty((bsz, pad_len), dtype=torch.long, pin_memory=True)
                    am_p = torch.empty((bsz, pad_len), dtype=torch.long, pin_memory=True)
                    pos_p = torch.empty((3, bsz, pad_len), dtype=torch.long, pin_memory=True) if self._opt_fast_pos else None
                    slots.append((ids_p, am_p, pos_p))
                seq_entry = [0, slots]
                if len(meta["seq_pin_bufs"]) < 16:
                    meta["seq_pin_bufs"][seq_pin_key] = seq_entry
                input_ids_cpu, attn_mask_cpu, pos_ids_cpu = slots[0]
                seq_entry[0] = 1
            else:
                input_ids_cpu = torch.empty((bsz, pad_len), dtype=torch.long)
                attn_mask_cpu = torch.empty((bsz, pad_len), dtype=torch.long)
                pos_ids_cpu = torch.empty((3, bsz, pad_len), dtype=torch.long) if self._opt_fast_pos else None
        else:
            slot_idx = seq_entry[0]
            seq_entry[0] = 1 - slot_idx
            input_ids_cpu, attn_mask_cpu, pos_ids_cpu = seq_entry[1][slot_idx]

        input_ids_cpu.fill_(meta["pad_id"])
        attn_mask_cpu.zero_()
        if pos_ids_cpu is not None:
            pos_ids_cpu.fill_(1)

        use_right_pad = self._opt_right_pad
        if use_right_pad:
            input_ids_cpu[:, :p_len] = vis_prefix_t
            if pos_ids_cpu is not None:
                pos_ids_cpu[:, :, :p_len] = prefix_pos.unsqueeze(1)
                max_rem = max_len - p_len
                ar_buf = meta["arange_cache"].get(cur_pos)
                if ar_buf is None or ar_buf.shape[0] < max_rem:
                    ar_buf = torch.arange(cur_pos, cur_pos + max(1024, max_rem), dtype=torch.long)
                    meta["arange_cache"][cur_pos] = ar_buf
            for b, (tids, seq_l) in enumerate(zip(text_ids_list, lengths)):
                t_len = len(tids)
                if t_len > 0:
                    input_ids_cpu[b, p_len : p_len + t_len] = torch.tensor(tids, dtype=torch.long)
                input_ids_cpu[b, p_len + t_len : seq_l] = suffix_t
                attn_mask_cpu[b, :seq_l] = 1
                if pos_ids_cpu is not None:
                    rem = t_len + suf_len
                    if rem > 0:
                        pos_ids_cpu[:, b, p_len:seq_l] = ar_buf[:rem].unsqueeze(0)
            flat_vis_idx_cpu = None
        else:
            row_vis_bases = torch.empty((bsz,), dtype=torch.long)
            for b, (tids, seq_l) in enumerate(zip(text_ids_list, lengths)):
                off = pad_len - seq_l
                input_ids_cpu[b, off : off + p_len] = vis_prefix_t
                t_len = len(tids)
                if t_len > 0:
                    input_ids_cpu[b, off + p_len : off + p_len + t_len] = torch.tensor(tids, dtype=torch.long)
                input_ids_cpu[b, off + p_len + t_len :] = suffix_t
                attn_mask_cpu[b, off:] = 1
                row_vis_bases[b] = b * pad_len + off
                if pos_ids_cpu is not None:
                    pos_ids_cpu[:, b, off : off + p_len] = prefix_pos
                    rem = t_len + suf_len
                    if rem > 0:
                        pos_ids_cpu[:, b, off + p_len :] = torch.arange(cur_pos, cur_pos + rem, dtype=torch.long).unsqueeze(0)
            flat_vis_idx_cpu = (row_vis_bases.unsqueeze(1) + local_vis_offs_t.unsqueeze(0)).reshape(-1)

        return (
            pin_buf,
            input_ids_cpu,
            attn_mask_cpu,
            pos_ids_cpu,
            flat_vis_idx_cpu,
            local_vis_offs_t,
            bsz,
            n_total,
            img_h,
            img_w,
            res_h,
            res_w,
            grid_t,
            grid_h,
            grid_w,
            gh_m,
            gw_m,
            tok_per_img,
            pref_key,
            pad_len,
            use_right_pad,
        )

    def stage_qwenvl_cpu_inputs(self, images, instructions) -> bool:
        """Background-thread entry point to pre-stage CPU image bytes and tokenization."""
        if (
            not getattr(self, "_ultra_inputs_ok", False)
            or not self._can_use_fast_inputs(images, None)
            or not images
            or len({len(imgs) for imgs in images}) != 1
        ):
            return False
        key = (tuple(id(im) for imgs in images for im in imgs), tuple(instructions))
        payload = self._stage_cpu_payload_ultra(images, instructions, allow_cuda_alloc=False)
        with self._staged_cpu_lock:
            if len(self._staged_cpu_cache) >= 2:
                self._staged_cpu_cache.clear()
            self._staged_cpu_cache[key] = payload
        return True

    def _build_qwenvl_inputs_ultra(self, images, instructions):
        """Ultra-fast GPU resize/normalize/patchify + pre-tokenized visual prefix + vectorized CPU position_ids."""
        meta = self._ultra_meta
        device = self.model.device
        payload = None
        if self._staged_cpu_cache:
            key = (tuple(id(im) for imgs in images for im in imgs), tuple(instructions))
            with self._staged_cpu_lock:
                payload = self._staged_cpu_cache.pop(key, None)
        if payload is None:
            payload = self._stage_cpu_payload_ultra(images, instructions, allow_cuda_alloc=True)

        (
            pin_buf,
            input_ids_cpu,
            attn_mask_cpu,
            pos_ids_cpu,
            flat_vis_idx_cpu,
            local_vis_offs_t,
            bsz,
            n_total,
            img_h,
            img_w,
            res_h,
            res_w,
            grid_t,
            grid_h,
            grid_w,
            gh_m,
            gw_m,
            tok_per_img,
            pref_key,
            pad_len,
            use_right_pad,
        ) = payload

        imgs_gpu = pin_buf.to(device, non_blocking=True).permute(0, 3, 1, 2)
        ps = meta["patch_size"]
        tps = meta["temporal_patch_size"]
        ms = meta["merge_size"]
        if res_h != img_h or res_w != img_w:
            imgs_gpu = _TVF.resize(
                imgs_gpu, [res_h, res_w], interpolation=_TVF.InterpolationMode.BICUBIC, antialias=True
            )
        norm_t = meta["norm_tensors"].get(device)
        if norm_t is None:
            mean_t = torch.tensor(meta["image_mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            std_t = torch.tensor(meta["image_std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            norm_t = (mean_t, std_t)
            meta["norm_tensors"][device] = norm_t
        mean_t, std_t = norm_t
        patches = imgs_gpu.float().mul_(meta["rescale_factor"]).sub_(mean_t).div_(std_t)

        # (N, 1, tps, 3, gh_m, ms, ps, gw_m, ms, ps) -> (N * grid_t * grid_h * grid_w, 3 * tps * ps * ps)
        patches = patches.unsqueeze(1).expand(n_total, tps, 3, res_h, res_w)
        patches = patches.reshape(n_total, grid_t, tps, 3, gh_m, ms, ps, gw_m, ms, ps)
        pixel_values = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(
            n_total * grid_t * grid_h * grid_w, 3 * tps * ps * ps
        )

        thw_key = (n_total, grid_t, grid_h, grid_w, device)
        image_grid_thw_gpu = meta["thw_gpu_cache"].get(thw_key)
        if image_grid_thw_gpu is None:
            image_grid_thw_gpu = torch.tensor(
                [[grid_t, grid_h, grid_w]] * n_total, dtype=torch.long, device=device
            )
            if len(meta["thw_gpu_cache"]) < 16:
                meta["thw_gpu_cache"][thw_key] = image_grid_thw_gpu

        input_ids_gpu = input_ids_cpu.to(device, non_blocking=True)
        attn_mask_gpu = attn_mask_cpu.to(device, non_blocking=True)
        batch_inputs = {
            "input_ids": input_ids_gpu,
            "attention_mask": attn_mask_gpu,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw_gpu,
        }
        if pos_ids_cpu is not None:
            batch_inputs["position_ids"] = pos_ids_cpu.to(device, non_blocking=True)

        if self._opt_fast_pos or self._opt_qwen_compile:
            qwen_model = getattr(self.model, "model", None)
            visual = getattr(qwen_model, "visual", None)
            lm = getattr(qwen_model, "language_model", None)
            if visual is not None:
                thw_tuple = ((grid_t, grid_h, grid_w),) * n_total
                visual._starvla_last_grid_meta = (
                    image_grid_thw_gpu.data_ptr(),
                    tuple(image_grid_thw_gpu.shape),
                    thw_tuple,
                )
                visual._starvla_uniform_chunks = (n_total * grid_t, grid_h * grid_w)
            if lm is not None:
                if use_right_pad:
                    lm._starvla_right_pad_mask = (attn_mask_gpu.data_ptr(), tuple(attn_mask_gpu.shape))
                else:
                    lm._starvla_right_pad_mask = None
            if qwen_model is not None and self._opt_fast_pos:
                if use_right_pad:
                    rp_key = (bsz, pad_len, pref_key, device)
                    flat_vis_idx_gpu = meta["rp_vis_idx_cache"].get(rp_key)
                    if flat_vis_idx_gpu is None:
                        row_bases = torch.arange(bsz, dtype=torch.long) * pad_len
                        flat_vis_idx_gpu = (row_bases.unsqueeze(1) + local_vis_offs_t.unsqueeze(0)).reshape(-1).to(device)
                        if len(meta["rp_vis_idx_cache"]) < 16:
                            meta["rp_vis_idx_cache"][rp_key] = flat_vis_idx_gpu
                else:
                    flat_vis_idx_gpu = flat_vis_idx_cpu.to(device, non_blocking=True)
                qwen_model._starvla_last_vis_meta = (
                    input_ids_gpu.data_ptr(),
                    tuple(input_ids_gpu.shape),
                    n_total * tok_per_img,
                    flat_vis_idx_gpu,
                )
        return batch_inputs

    def _build_qwenvl_inputs_fast(self, images, instructions):
        """Fast GPU-accelerated image preprocessing + CPU RoPE index preparation."""
        if (
            self._init_ultra_fast_inputs_meta()
            and len(images) > 0
            and len({len(imgs) for imgs in images}) == 1
        ):
            return self._build_qwenvl_inputs_ultra(images, instructions)

        device = self.model.device
        flat_imgs = [im for imgs in images for im in imgs]
        arr = np.stack([np.asarray(im, dtype=np.uint8) for im in flat_imgs], axis=0)  # (N, H, W, 3)
        imgs_gpu = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device, non_blocking=True)
        img_out = self.processor.image_processor(images=imgs_gpu, return_tensors="pt", device=device)
        pixel_values = img_out["pixel_values"]
        image_grid_thw_cpu = img_out["image_grid_thw"]  # CPU int64 tensor (N, 3)

        has_cot = "CoT_prompt" in self.config.datasets.vla_data
        cot_prompt = self.config.datasets.vla_data.get("CoT_prompt", "") if has_cot else ""
        messages = []
        for imgs, instruction in zip(images, instructions):
            prompt = cot_prompt.replace("{instruction}", instruction) if has_cot else instruction
            content = [{"type": "image"} for _ in imgs]
            content.append({"type": "text", "text": prompt})
            messages.append([{"role": "user", "content": content}])

        texts = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_token = self.processor.image_token
        merge_sq = self.processor.image_processor.merge_size ** 2
        thw_list = image_grid_thw_cpu.tolist()
        img_idx = 0
        expanded_texts = []
        for t in texts:
            while image_token in t:
                g = thw_list[img_idx]
                num_tok = (g[0] * g[1] * g[2]) // merge_sq
                t = t.replace(image_token, "<|starvla_img_ph|>" * num_tok, 1)
                img_idx += 1
            expanded_texts.append(t.replace("<|starvla_img_ph|>", image_token))

        tok_kwargs = {"padding": True, "return_tensors": "pt"}
        if self._opt_pad_mult > 1:
            tok_kwargs["pad_to_multiple_of"] = self._opt_pad_mult
        batch_inputs = self.processor.tokenizer(expanded_texts, **tok_kwargs)
        position_ids_cpu = None
        if self._opt_fast_pos and hasattr(self.model, "model") and hasattr(self.model.model, "get_rope_index"):
            position_ids_cpu, _ = self.model.model.get_rope_index(
                input_ids=batch_inputs["input_ids"],
                image_grid_thw=image_grid_thw_cpu,
                attention_mask=batch_inputs["attention_mask"],
            )

        input_ids_cpu = batch_inputs["input_ids"]
        input_ids_gpu = input_ids_cpu.to(device, non_blocking=True)
        batch_inputs["input_ids"] = input_ids_gpu
        batch_inputs["attention_mask"] = batch_inputs["attention_mask"].to(device, non_blocking=True)
        image_grid_thw_gpu = image_grid_thw_cpu.to(device, non_blocking=True)
        batch_inputs["pixel_values"] = pixel_values
        batch_inputs["image_grid_thw"] = image_grid_thw_gpu
        if position_ids_cpu is not None:
            batch_inputs["position_ids"] = position_ids_cpu.to(device, non_blocking=True)

        if self._opt_fast_pos or self._opt_qwen_compile:
            qwen_model = getattr(self.model, "model", None)
            visual = getattr(qwen_model, "visual", None)
            lm = getattr(qwen_model, "language_model", None)
            if lm is not None:
                lm._starvla_right_pad_mask = None
            if visual is not None:
                thw_tuple = tuple(map(tuple, thw_list))
                visual._starvla_last_grid_meta = (
                    image_grid_thw_gpu.data_ptr(),
                    tuple(image_grid_thw_gpu.shape),
                    thw_tuple,
                )
                chunk_lens = [g[1] * g[2] for g in thw_tuple for _ in range(g[0])]
                if chunk_lens and len(set(chunk_lens)) == 1:
                    visual._starvla_uniform_chunks = (len(chunk_lens), chunk_lens[0])
                else:
                    visual._starvla_uniform_chunks = None
            if qwen_model is not None and self._opt_fast_pos:
                img_tok_id = int(qwen_model.config.image_token_id)
                flat_vis_idx_cpu = torch.nonzero(input_ids_cpu.view(-1) == img_tok_id, as_tuple=False).squeeze(-1)
                expected_vis = sum((g[0] * g[1] * g[2]) // merge_sq for g in thw_list)
                if flat_vis_idx_cpu.numel() == expected_vis:
                    qwen_model._starvla_last_vis_meta = (
                        input_ids_gpu.data_ptr(),
                        tuple(input_ids_gpu.shape),
                        expected_vis,
                        flat_vis_idx_cpu.to(device, non_blocking=True),
                    )
        return batch_inputs

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follow Oficial Qwen3-VL Instruct format: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
        """
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        if self._can_use_fast_inputs(images, solutions):
            return self._build_qwenvl_inputs_fast(images, instructions)

        # Create messages: one message per sample
        messages = []
        for imgs, instruction in zip(images, instructions):
            content = [{"type": "image", "image": img} for img in imgs]

            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # Preparation for inference

        batch_inputs = self.processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )

        # if solutions, mask out the solution tokens in labels
        if solutions is not None:  #  here only for fast_tokenizer now.
            action_token_min = _ACTION_TOKEN_MIN  # how can we know this range? --> we has other way for this, but is slower see qwenhelix branch
            action_token_max = _ACTION_TOKEN_MAX  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
            labels = batch_inputs["input_ids"].clone()
            # For each sequence in the batch, find the first occurrence of an action token.
            for i in range(labels.size(0)):
                seq = labels[i]
                # Create a mask for tokens within the action token range.
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # Mask out all tokens before the first action token.
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # If no action token is found, mask the entire sequence.
                    seq[:] = IGNORE_INDEX
                    RuntimeWarning(
                        "action token are on in yout tokenizer, plz see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md."
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100  ## mask out pad tokens as well
            batch_inputs["labels"] = labels

        return batch_inputs.to(self.model.device)


if __name__ == "__main__":
    import argparse
    import os

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)

    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"
    qwen_vl = _QWen3_VL_Interface(cfg)
    pass
