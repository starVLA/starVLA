# SPDX-FileCopyrightText: Copyright (c) 2025-26 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by [Jiajun Fu / Tsinghua University] in [2026].
# Modification: [add configurable encoder masking and alternating vision-language attention to DiT].
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import types
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.activations import GELU as DiffusersGELU
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


_SLICED_DROPOUT_DUMMY_CACHE: dict = {}
_TRITON_DROPOUT_DEV_META: dict = {}  # dev_idx -> (verified_ok: bool, sm_count: int, gen)


if _HAS_TRITON:

    @triton.jit
    def _philox4x32_10_curand(c0, c1, c2, c3, k0, k1):
        M0: tl.constexpr = 0xD2511F53
        M1: tl.constexpr = 0xCD9E8D57
        W0: tl.constexpr = 0x9E3779B9
        W1: tl.constexpr = 0xBB67AE85
        for r in tl.static_range(10):
            hi0 = tl.math.umulhi(M0, c0)
            lo0 = (M0 * c0).to(tl.uint32)
            hi1 = tl.math.umulhi(M1, c2)
            lo1 = (M1 * c2).to(tl.uint32)
            c0_n = hi1 ^ c1 ^ k0
            c1_n = lo1
            c2_n = hi0 ^ c3 ^ k1
            c3_n = lo0
            c0, c1, c2, c3 = c0_n, c1_n, c2_n, c3_n
            if r < 9:
                k0 = (k0 + W0).to(tl.uint32)
                k1 = (k1 + W1).to(tl.uint32)
        return c0, c1, c2, c3

    @triton.jit
    def _curand_uniform(x):
        return x.to(tl.float32) * 2.3283064e-10 + 1.1641532e-10

    @triton.jit
    def _triton_sliced_dropout_fwd_kernel(
        x_ptr,
        res_ptr,
        out_ptr,
        mask_ptr,
        total_live_vecs,
        live_vecs_per_batch,
        full_vecs_per_batch,
        dead_vecs_per_batch,
        total_threads,
        seed_lo,
        seed_hi,
        base_ctr,
        delta_ctr,
        keep_prob,
        scale,
        IS_DOUBLE: tl.constexpr,
        ADD_RES: tl.constexpr,
        BLOCK_VECS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        v_idx = pid * BLOCK_VECS + tl.arange(0, BLOCK_VECS)
        valid = v_idx < total_live_vecs

        b = v_idx // live_vecs_per_batch
        rem = v_idx - b * live_vecs_per_batch
        full_vec_idx = b * full_vecs_per_batch + dead_vecs_per_batch + rem

        loop_idx = full_vec_idx // total_threads
        tid = full_vec_idx - loop_idx * total_threads

        ctr1 = base_ctr + loop_idx.to(tl.uint64)
        c0 = (ctr1 & 0xFFFFFFFF).to(tl.uint32)
        c1 = ((ctr1 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        c2 = tid.to(tl.uint32)
        c3 = tl.zeros_like(c0)
        k0 = tl.full(c0.shape, seed_lo, dtype=tl.uint32)
        k1 = tl.full(c0.shape, seed_hi, dtype=tl.uint32)

        r0, r1, r2, r3 = _philox4x32_10_curand(c0, c1, c2, c3, k0, k1)
        m0 = _curand_uniform(r0) < keep_prob
        m1 = _curand_uniform(r1) < keep_prob
        m2 = _curand_uniform(r2) < keep_prob
        m3 = _curand_uniform(r3) < keep_prob

        base_el = v_idx * 4
        x0 = tl.load(x_ptr + base_el + 0, mask=valid, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base_el + 1, mask=valid, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base_el + 2, mask=valid, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base_el + 3, mask=valid, other=0.0).to(tl.float32)

        y0 = tl.where(m0, x0 * scale, 0.0)
        y1 = tl.where(m1, x1 * scale, 0.0)
        y2 = tl.where(m2, x2 * scale, 0.0)
        y3 = tl.where(m3, x3 * scale, 0.0)

        if IS_DOUBLE:
            ctr2 = ctr1 + delta_ctr
            c0_2 = (ctr2 & 0xFFFFFFFF).to(tl.uint32)
            c1_2 = ((ctr2 >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0_2, r1_2, r2_2, r3_2 = _philox4x32_10_curand(c0_2, c1_2, c2, c3, k0, k1)
            n0 = _curand_uniform(r0_2) < keep_prob
            n1 = _curand_uniform(r1_2) < keep_prob
            n2 = _curand_uniform(r2_2) < keep_prob
            n3 = _curand_uniform(r3_2) < keep_prob
            y0 = tl.where(n0, y0 * scale, 0.0)
            y1 = tl.where(n1, y1 * scale, 0.0)
            y2 = tl.where(n2, y2 * scale, 0.0)
            y3 = tl.where(n3, y3 * scale, 0.0)
            m0 = m0 & n0
            m1 = m1 & n1
            m2 = m2 & n2
            m3 = m3 & n3

        if ADD_RES:
            y0 = y0 + tl.load(res_ptr + base_el + 0, mask=valid, other=0.0).to(tl.float32)
            y1 = y1 + tl.load(res_ptr + base_el + 1, mask=valid, other=0.0).to(tl.float32)
            y2 = y2 + tl.load(res_ptr + base_el + 2, mask=valid, other=0.0).to(tl.float32)
            y3 = y3 + tl.load(res_ptr + base_el + 3, mask=valid, other=0.0).to(tl.float32)

        out_dt = out_ptr.dtype.element_ty
        tl.store(out_ptr + base_el + 0, y0.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 1, y1.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 2, y2.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 3, y3.to(out_dt), mask=valid)

        packed = (
            m0.to(tl.uint8)
            | (m1.to(tl.uint8) << 1)
            | (m2.to(tl.uint8) << 2)
            | (m3.to(tl.uint8) << 3)
        )
        tl.store(mask_ptr + v_idx, packed, mask=valid)

    @triton.jit
    def _triton_sliced_dropout_cg_fwd_kernel(
        x_ptr,
        res_ptr,
        out_ptr,
        mask_ptr,
        rng_ptr,
        total_live_vecs,
        live_vecs_per_batch,
        full_vecs_per_batch,
        dead_vecs_per_batch,
        total_threads,
        layer_ctr_off,
        delta_ctr,
        keep_prob,
        scale,
        IS_DOUBLE: tl.constexpr,
        ADD_RES: tl.constexpr,
        BLOCK_VECS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        v_idx = pid * BLOCK_VECS + tl.arange(0, BLOCK_VECS)
        valid = v_idx < total_live_vecs

        b = v_idx // live_vecs_per_batch
        rem = v_idx - b * live_vecs_per_batch
        full_vec_idx = b * full_vecs_per_batch + dead_vecs_per_batch + rem

        loop_idx = full_vec_idx // total_threads
        tid = full_vec_idx - loop_idx * total_threads

        seed_lo = tl.load(rng_ptr + 0).to(tl.uint32)
        seed_hi = tl.load(rng_ptr + 1).to(tl.uint32)
        base_ctr = tl.load(rng_ptr + 2).to(tl.uint64) + layer_ctr_off.to(tl.uint64)

        ctr1 = base_ctr + loop_idx.to(tl.uint64)
        c0 = (ctr1 & 0xFFFFFFFF).to(tl.uint32)
        c1 = ((ctr1 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        c2 = tid.to(tl.uint32)
        c3 = tl.zeros_like(c0)
        k0 = tl.full(c0.shape, seed_lo, dtype=tl.uint32)
        k1 = tl.full(c0.shape, seed_hi, dtype=tl.uint32)

        r0, r1, r2, r3 = _philox4x32_10_curand(c0, c1, c2, c3, k0, k1)
        m0 = _curand_uniform(r0) < keep_prob
        m1 = _curand_uniform(r1) < keep_prob
        m2 = _curand_uniform(r2) < keep_prob
        m3 = _curand_uniform(r3) < keep_prob

        base_el = v_idx * 4
        x0 = tl.load(x_ptr + base_el + 0, mask=valid, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base_el + 1, mask=valid, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base_el + 2, mask=valid, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base_el + 3, mask=valid, other=0.0).to(tl.float32)

        y0 = tl.where(m0, x0 * scale, 0.0)
        y1 = tl.where(m1, x1 * scale, 0.0)
        y2 = tl.where(m2, x2 * scale, 0.0)
        y3 = tl.where(m3, x3 * scale, 0.0)

        if IS_DOUBLE:
            ctr2 = ctr1 + delta_ctr
            c0_2 = (ctr2 & 0xFFFFFFFF).to(tl.uint32)
            c1_2 = ((ctr2 >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0_2, r1_2, r2_2, r3_2 = _philox4x32_10_curand(c0_2, c1_2, c2, c3, k0, k1)
            n0 = _curand_uniform(r0_2) < keep_prob
            n1 = _curand_uniform(r1_2) < keep_prob
            n2 = _curand_uniform(r2_2) < keep_prob
            n3 = _curand_uniform(r3_2) < keep_prob
            y0 = tl.where(n0, y0 * scale, 0.0)
            y1 = tl.where(n1, y1 * scale, 0.0)
            y2 = tl.where(n2, y2 * scale, 0.0)
            y3 = tl.where(n3, y3 * scale, 0.0)
            m0 = m0 & n0
            m1 = m1 & n1
            m2 = m2 & n2
            m3 = m3 & n3

        if ADD_RES:
            y0 = y0 + tl.load(res_ptr + base_el + 0, mask=valid, other=0.0).to(tl.float32)
            y1 = y1 + tl.load(res_ptr + base_el + 1, mask=valid, other=0.0).to(tl.float32)
            y2 = y2 + tl.load(res_ptr + base_el + 2, mask=valid, other=0.0).to(tl.float32)
            y3 = y3 + tl.load(res_ptr + base_el + 3, mask=valid, other=0.0).to(tl.float32)

        out_dt = out_ptr.dtype.element_ty
        tl.store(out_ptr + base_el + 0, y0.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 1, y1.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 2, y2.to(out_dt), mask=valid)
        tl.store(out_ptr + base_el + 3, y3.to(out_dt), mask=valid)

        packed = (
            m0.to(tl.uint8)
            | (m1.to(tl.uint8) << 1)
            | (m2.to(tl.uint8) << 2)
            | (m3.to(tl.uint8) << 3)
        )
        tl.store(mask_ptr + v_idx, packed, mask=valid)

    @triton.jit
    def _triton_sliced_dropout_bwd_kernel(
        dy_ptr,
        mask_ptr,
        dx_ptr,
        total_live_vecs,
        scale,
        IS_DOUBLE: tl.constexpr,
        BLOCK_VECS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        v_idx = pid * BLOCK_VECS + tl.arange(0, BLOCK_VECS)
        valid = v_idx < total_live_vecs
        packed = tl.load(mask_ptr + v_idx, mask=valid, other=0)
        m0 = (packed & 1) != 0
        m1 = (packed & 2) != 0
        m2 = (packed & 4) != 0
        m3 = (packed & 8) != 0
        base_el = v_idx * 4
        dy0 = tl.load(dy_ptr + base_el + 0, mask=valid, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_ptr + base_el + 1, mask=valid, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_ptr + base_el + 2, mask=valid, other=0.0).to(tl.float32)
        dy3 = tl.load(dy_ptr + base_el + 3, mask=valid, other=0.0).to(tl.float32)
        if IS_DOUBLE:
            dx0 = tl.where(m0, (dy0 * scale) * scale, 0.0)
            dx1 = tl.where(m1, (dy1 * scale) * scale, 0.0)
            dx2 = tl.where(m2, (dy2 * scale) * scale, 0.0)
            dx3 = tl.where(m3, (dy3 * scale) * scale, 0.0)
        else:
            dx0 = tl.where(m0, dy0 * scale, 0.0)
            dx1 = tl.where(m1, dy1 * scale, 0.0)
            dx2 = tl.where(m2, dy2 * scale, 0.0)
            dx3 = tl.where(m3, dy3 * scale, 0.0)
        out_dt = dx_ptr.dtype.element_ty
        tl.store(dx_ptr + base_el + 0, dx0.to(out_dt), mask=valid)
        tl.store(dx_ptr + base_el + 1, dx1.to(out_dt), mask=valid)
        tl.store(dx_ptr + base_el + 2, dx2.to(out_dt), mask=valid)
        tl.store(dx_ptr + base_el + 3, dx3.to(out_dt), mask=valid)

    @triton.jit
    def _triton_pack_fp32_to_bf16_kernel(
        src_ptrs,
        chunk_tidx,
        chunk_src_off,
        chunk_dst_off,
        chunk_len,
        dst_bf16_ptr,
        CHUNK_EL: tl.constexpr,
        BLOCK_EL: tl.constexpr,
    ):
        cid = tl.program_id(0)
        tidx = tl.load(chunk_tidx + cid)
        src_off = tl.load(chunk_src_off + cid).to(tl.int64)
        dst_off = tl.load(chunk_dst_off + cid).to(tl.int64)
        n_el = tl.load(chunk_len + cid)
        s_ptr = tl.load(src_ptrs + tidx).to(tl.pointer_type(tl.float32)) + src_off
        d_ptr = dst_bf16_ptr + dst_off
        offs = tl.arange(0, BLOCK_EL)
        for base in range(0, CHUNK_EL, BLOCK_EL):
            idx = base + offs
            m = idx < n_el
            v = tl.load(s_ptr + idx, mask=m, other=0.0)
            tl.store(d_ptr + idx, v.to(tl.bfloat16), mask=m)


def _get_triton_dropout_meta(dev_idx: int):
    global _ACTIVE_CG_DROPOUT_CTX
    meta = _TRITON_DROPOUT_DEV_META.get(dev_idx)
    if meta is not None:
        return meta
    if not _HAS_TRITON or not torch.cuda.is_available():
        meta = (False, 0, None)
        _TRITON_DROPOUT_DEV_META[dev_idx] = meta
        return meta
    sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    gen = torch.cuda.default_generators[dev_idx]
    # Live bitwise self-check against PyTorch's native F.dropout (saving/restoring RNG & CG ctx)
    saved_state = gen.get_state()
    saved_cg_ctx = _ACTIVE_CG_DROPOUT_CTX
    _ACTIVE_CG_DROPOUT_CTX = None
    ok = False
    try:
        x_full = torch.ones((4, 40, 256), device=torch.device("cuda", dev_idx), dtype=torch.float32)
        x_live = x_full[:, 32:, :].contiguous()
        gen.manual_seed(987654321)
        y_ref = F.dropout(x_full, p=0.2, training=True)[:, 32:, :]
        off_ref = gen.get_offset()

        gen.manual_seed(987654321)
        y_tri, _ = _run_triton_sliced_dropout_fwd(x_live, None, 0.2, 32, False, False, sm_count, gen)
        off_tri = gen.get_offset()
        ok = (off_ref == off_tri) and torch.equal(y_ref, y_tri)
    except Exception:
        ok = False
    finally:
        _ACTIVE_CG_DROPOUT_CTX = saved_cg_ctx
        gen.set_state(saved_state)
    meta = (ok, sm_count, gen)
    _TRITON_DROPOUT_DEV_META[dev_idx] = meta
    return meta


_ACTIVE_CG_DROPOUT_CTX = None  # [rng_buf_gpu, ctr_offset_accum_u64, total_byte_advance]


def _run_triton_sliced_dropout_fwd(
    x_live: torch.Tensor,
    residual: Optional[torch.Tensor],
    p: float,
    dead_tokens: int,
    is_double: bool,
    add_res: bool,
    sm_count: int,
    gen,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_sz, t_live, dim = x_live.shape
    t_full = dead_tokens + t_live
    full_numel = b_sz * t_full * dim
    block_size = 256
    max_blocks = sm_count * 8
    grid_ref = min((full_numel + block_size * 4 - 1) // (block_size * 4), max_blocks)
    total_threads = grid_ref * block_size
    counter_offset = ((full_numel - 1) // (total_threads * 4) + 1) * 4
    advance_bytes = 2 * counter_offset if is_double else counter_offset

    x_c = x_live.contiguous()
    res_c = residual.contiguous() if (add_res and residual is not None) else x_c
    total_live_vecs = x_c.numel() // 4
    out = torch.empty_like(x_c)
    packed_mask = torch.empty((total_live_vecs,), device=x_c.device, dtype=torch.uint8)
    BLOCK_VECS = 256
    grid = ((total_live_vecs + BLOCK_VECS - 1) // BLOCK_VECS,)

    cg_ctx = _ACTIVE_CG_DROPOUT_CTX
    if cg_ctx is not None:
        rng_buf = cg_ctx[0]
        layer_off = cg_ctx[1]
        cg_ctx[1] = layer_off + (advance_bytes >> 2)
        cg_ctx[2] += advance_bytes
        _triton_sliced_dropout_cg_fwd_kernel[grid](
            x_c,
            res_c,
            out,
            packed_mask,
            rng_buf,
            total_live_vecs,
            (t_live * dim) // 4,
            (t_full * dim) // 4,
            (dead_tokens * dim) // 4,
            total_threads,
            layer_off,
            counter_offset >> 2,
            1.0 - p,
            1.0 / (1.0 - p),
            IS_DOUBLE=is_double,
            ADD_RES=add_res,
            BLOCK_VECS=BLOCK_VECS,
        )
        return out, packed_mask

    seed = gen.initial_seed()
    offset = gen.get_offset()
    gen.set_offset(offset + advance_bytes)

    seed_lo = seed & 0xFFFFFFFF
    seed_hi = (seed >> 32) & 0xFFFFFFFF
    base_ctr = offset >> 2
    delta_ctr = counter_offset >> 2

    _triton_sliced_dropout_fwd_kernel[grid](
        x_c,
        res_c,
        out,
        packed_mask,
        total_live_vecs,
        (t_live * dim) // 4,
        (t_full * dim) // 4,
        (dead_tokens * dim) // 4,
        total_threads,
        seed_lo,
        seed_hi,
        base_ctr,
        delta_ctr,
        1.0 - p,
        1.0 / (1.0 - p),
        IS_DOUBLE=is_double,
        ADD_RES=add_res,
        BLOCK_VECS=BLOCK_VECS,
    )
    return out, packed_mask


def _run_triton_sliced_dropout_bwd(
    grad_out: torch.Tensor, packed_mask: torch.Tensor, scale: float, is_double: bool
) -> torch.Tensor:
    g_c = grad_out.contiguous()
    total_live_vecs = g_c.numel() // 4
    dx = torch.empty_like(g_c)
    BLOCK_VECS = 256
    grid = ((total_live_vecs + BLOCK_VECS - 1) // BLOCK_VECS,)
    _triton_sliced_dropout_bwd_kernel[grid](
        g_c,
        packed_mask,
        dx,
        total_live_vecs,
        scale,
        IS_DOUBLE=is_double,
        BLOCK_VECS=BLOCK_VECS,
    )
    return dx


@torch.library.custom_op("starvla::sliced_dropout_bwd_fast", mutates_args=())
def _sliced_dropout_bwd_fast_op(
    grad_out: torch.Tensor, packed_mask: torch.Tensor, scale: float, is_double: bool
) -> torch.Tensor:
    return _run_triton_sliced_dropout_bwd(grad_out, packed_mask, scale, is_double)


@_sliced_dropout_bwd_fast_op.register_fake
def _sliced_dropout_bwd_fast_fake(
    grad_out: torch.Tensor, packed_mask: torch.Tensor, scale: float, is_double: bool
) -> torch.Tensor:
    return torch.empty_like(grad_out)


@torch.library.custom_op("starvla::sliced_dropout_fast", mutates_args=())
def _sliced_dropout_fast_op(x_live: torch.Tensor, p: float, dead_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    ok, sm_count, gen = _get_triton_dropout_meta(x_live.device.index)
    if ok and x_live.dtype in (torch.float32, torch.bfloat16) and (x_live.shape[-1] % 4 == 0):
        return _run_triton_sliced_dropout_fwd(x_live, None, p, dead_tokens, False, False, sm_count, gen)
    # Fallback to reference _fused_dropout path (pack mask into uint8 matching shape)
    out, mask_live = _sliced_dropout_op(x_live, p, dead_tokens)
    m4 = mask_live.view(-1, 4)
    packed = m4[:, 0] | (m4[:, 1] << 1) | (m4[:, 2] << 2) | (m4[:, 3] << 3)
    return out, packed


@_sliced_dropout_fast_op.register_fake
def _sliced_dropout_fast_fake(x_live: torch.Tensor, p: float, dead_tokens: int):
    return torch.empty_like(x_live), torch.empty((x_live.numel() // 4,), device=x_live.device, dtype=torch.uint8)


def _sliced_dropout_fast_setup(ctx, inputs, output):
    _, p, _ = inputs
    _, packed_mask = output
    ctx.scale = 1.0 / (1.0 - p)
    ctx.save_for_backward(packed_mask)


def _sliced_dropout_fast_bwd(ctx, grad_out, _grad_mask):
    (packed_mask,) = ctx.saved_tensors
    return _sliced_dropout_bwd_fast_op(grad_out, packed_mask, ctx.scale, False), None, None


_sliced_dropout_fast_op.register_autograd(_sliced_dropout_fast_bwd, setup_context=_sliced_dropout_fast_setup)


@torch.library.custom_op("starvla::sliced_dropout_add_fast", mutates_args=())
def _sliced_dropout_add_fast_op(
    x_live: torch.Tensor, residual: torch.Tensor, p: float, dead_tokens: int, is_double: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    ok, sm_count, gen = _get_triton_dropout_meta(x_live.device.index)
    if (
        ok
        and x_live.dtype in (torch.float32, torch.bfloat16)
        and residual.dtype == x_live.dtype
        and (x_live.shape[-1] % 4 == 0)
    ):
        return _run_triton_sliced_dropout_fwd(x_live, residual, p, dead_tokens, is_double, True, sm_count, gen)
    out, m1 = _sliced_dropout_op(x_live, p, dead_tokens)
    if is_double:
        out, m2 = _sliced_dropout_op(out, p, dead_tokens)
        m1 = m1 & m2
    m4 = m1.view(-1, 4)
    packed = m4[:, 0] | (m4[:, 1] << 1) | (m4[:, 2] << 2) | (m4[:, 3] << 3)
    return out + residual, packed


@_sliced_dropout_add_fast_op.register_fake
def _sliced_dropout_add_fast_fake(
    x_live: torch.Tensor, residual: torch.Tensor, p: float, dead_tokens: int, is_double: bool
):
    return torch.empty_like(x_live), torch.empty((x_live.numel() // 4,), device=x_live.device, dtype=torch.uint8)


def _sliced_dropout_add_fast_setup(ctx, inputs, output):
    _, _, p, _, is_double = inputs
    _, packed_mask = output
    ctx.scale = 1.0 / (1.0 - p)
    ctx.is_double = is_double
    ctx.save_for_backward(packed_mask)


def _sliced_dropout_add_fast_bwd(ctx, grad_out, _grad_mask):
    (packed_mask,) = ctx.saved_tensors
    dx = _sliced_dropout_bwd_fast_op(grad_out, packed_mask, ctx.scale, ctx.is_double)
    return dx, grad_out, None, None, None


_sliced_dropout_add_fast_op.register_autograd(_sliced_dropout_add_fast_bwd, setup_context=_sliced_dropout_add_fast_setup)


_OPT_FAST_SLICED_DROPOUT_FLAG: Optional[bool] = None
_DIT_LINEAR_FN = F.linear
_OPT_DIT_MERGED_TEMB_FLAG: bool = False


def _use_fast_sliced_dropout() -> bool:
    global _OPT_FAST_SLICED_DROPOUT_FLAG
    if _OPT_FAST_SLICED_DROPOUT_FLAG is None:
        _OPT_FAST_SLICED_DROPOUT_FLAG = os.environ.get("OPT_FAST_SLICED_DROPOUT", "0") == "1"
    return _OPT_FAST_SLICED_DROPOUT_FLAG


def _configure_dit_linear_and_temb():
    global _DIT_LINEAR_FN, _OPT_DIT_MERGED_TEMB_FLAG
    _OPT_DIT_MERGED_TEMB_FLAG = os.environ.get("OPT_DIT_MERGED_TEMB", "0") == "1"
    if os.environ.get("OPT_CUBLASLT_DIT", "0") == "1" or os.environ.get("OPT_CUBLASLT_LINEAR", "0") == "1":
        try:
            from starVLA.model.modules.cublaslt_linear import cublaslt_linear_fast, is_available
            if is_available():
                _DIT_LINEAR_FN = cublaslt_linear_fast
                return
        except Exception:
            pass
    _DIT_LINEAR_FN = F.linear


def _use_merged_temb() -> bool:
    return _OPT_DIT_MERGED_TEMB_FLAG


def _dit_linear(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _DIT_LINEAR_FN(x, w, b)


def _dit_linear_opt(
    x: torch.Tensor,
    w: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    compute_bf16: bool = False,
) -> torch.Tensor:
    if compute_bf16:
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        if b is not None and b.dtype != torch.bfloat16:
            b = b.to(torch.bfloat16)
    return _DIT_LINEAR_FN(x, w, b)


@torch.library.custom_op("starvla::sliced_dropout", mutates_args=())
def _sliced_dropout_op(x_live: torch.Tensor, p: float, dead_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Bitwise-exact CUDA dropout on the trailing live token slice [:, dead_tokens:, :].

    Produces the exact same Bernoulli mask and CUDA Philox RNG advance as running
    ``F.dropout`` on the full ``(B, dead_tokens + T_live, D)`` tensor while only
    materializing and saving the compact ``(B, T_live, D)`` mask for backward.
    """
    b_sz, t_live, dim = x_live.shape
    key = (b_sz, t_live + dead_tokens, dim, x_live.device)
    dummy = _SLICED_DROPOUT_DUMMY_CACHE.get(key)
    if dummy is None:
        dummy = torch.empty((b_sz, t_live + dead_tokens, dim), device=x_live.device, dtype=torch.float16)
        if len(_SLICED_DROPOUT_DUMMY_CACHE) < 16:
            _SLICED_DROPOUT_DUMMY_CACHE[key] = dummy
    _, full_mask = torch._fused_dropout(dummy, 1.0 - p)
    mask_live = full_mask[:, dead_tokens:, :].contiguous()
    out = torch._masked_scale(x_live.contiguous(), mask_live, 1.0 / (1.0 - p))
    return out, mask_live


@_sliced_dropout_op.register_fake
def _sliced_dropout_fake(x_live: torch.Tensor, p: float, dead_tokens: int):
    return torch.empty_like(x_live), torch.empty(x_live.shape, device=x_live.device, dtype=torch.uint8)


def _sliced_dropout_setup(ctx, inputs, output):
    _, p, _ = inputs
    _, mask_live = output
    ctx.scale = 1.0 / (1.0 - p)
    ctx.save_for_backward(mask_live)


def _sliced_dropout_bwd(ctx, grad_out, _grad_mask):
    (mask_live,) = ctx.saved_tensors
    return torch._masked_scale(grad_out.contiguous(), mask_live, ctx.scale), None, None


_sliced_dropout_op.register_autograd(_sliced_dropout_bwd, setup_context=_sliced_dropout_setup)


def _apply_dropout(x: torch.Tensor, p: float, training: bool, dead_prefix_tokens: int = 0) -> torch.Tensor:
    if not training or p <= 0.0:
        return x
    if dead_prefix_tokens > 0 and x.device.type == "cuda" and x.ndim == 3:
        if _use_fast_sliced_dropout() and x.dtype in (torch.float32, torch.bfloat16) and (x.shape[-1] % 4 == 0):
            return _sliced_dropout_fast_op(x, p, dead_prefix_tokens)[0]
        return _sliced_dropout_op(x, p, dead_prefix_tokens)[0]
    return F.dropout(x, p=p, training=True)


def _apply_dropout_add(
    x: torch.Tensor,
    residual: torch.Tensor,
    p: float,
    has_second_dropout: bool,
    training: bool,
    dead_prefix_tokens: int = 0,
) -> torch.Tensor:
    if not training or p <= 0.0:
        return x + residual
    if (
        dead_prefix_tokens > 0
        and _use_fast_sliced_dropout()
        and x.device.type == "cuda"
        and x.ndim == 3
        and x.dtype in (torch.float32, torch.bfloat16)
        and residual.dtype == x.dtype
        and (x.shape[-1] % 4 == 0)
    ):
        return _sliced_dropout_add_fast_op(x, residual, p, dead_prefix_tokens, has_second_dropout)[0]
    out = _apply_dropout(x, p, training, dead_prefix_tokens)
    if has_second_dropout:
        out = _apply_dropout(out, p, training, dead_prefix_tokens)
    return out + residual


def _dit_cross_block_eager(
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: Optional[torch.Tensor],
    temb: torch.Tensor,
    n1_w: torch.Tensor,
    n1_b: Optional[torch.Tensor],
    n1_norm_w: Optional[torch.Tensor],
    n1_norm_b: Optional[torch.Tensor],
    n1_eps: float,
    wq: torch.Tensor,
    bq: Optional[torch.Tensor],
    wk: torch.Tensor,
    bk: Optional[torch.Tensor],
    wv: torch.Tensor,
    bv: Optional[torch.Tensor],
    wo: torch.Tensor,
    bo: Optional[torch.Tensor],
    n3_w: Optional[torch.Tensor],
    n3_b: Optional[torch.Tensor],
    n3_eps: float,
    ff0_w: torch.Tensor,
    ff0_b: Optional[torch.Tensor],
    ff2_w: torch.Tensor,
    ff2_b: Optional[torch.Tensor],
    heads: int,
    head_dim: int,
    dropout_p: float,
    has_final_dropout: bool,
    has_ff_final_dropout: bool,
    gelu_approx: str,
    training: bool,
    dead_prefix_tokens: int,
    compute_bf16: bool = False,
) -> torch.Tensor:
    dim = hidden_states.shape[-1]
    t_mod = _dit_linear_opt(F.silu(temb), n1_w, n1_b, compute_bf16)
    scale, shift = t_mod.chunk(2, dim=1)
    if compute_bf16:
        norm_h = (
            F.layer_norm(hidden_states.float(), (dim,), n1_norm_w, n1_norm_b, n1_eps)
            * (1.0 + scale.float()[:, None])
            + shift.float()[:, None]
        ).to(torch.bfloat16)
    else:
        norm_h = F.layer_norm(hidden_states, (dim,), n1_norm_w, n1_norm_b, n1_eps) * (1 + scale[:, None]) + shift[:, None]

    b_q, t_q, _ = norm_h.shape
    b_kv, s_kv, _ = encoder_hidden_states.shape
    rep_r = b_q // b_kv

    q = _dit_linear_opt(norm_h, wq, bq, compute_bf16)
    if bk is not None and bv is not None and wk.shape == wv.shape:
        if compute_bf16:
            wkv = torch.cat([wk.to(torch.bfloat16), wv.to(torch.bfloat16)], dim=0)
            bkv = torch.cat([bk.to(torch.bfloat16), bv.to(torch.bfloat16)], dim=0)
            enc_in = encoder_hidden_states if encoder_hidden_states.dtype == torch.bfloat16 else encoder_hidden_states.to(torch.bfloat16)
            kv = _dit_linear(enc_in, wkv, bkv).view(b_kv, s_kv, 2, heads, head_dim)
        else:
            wkv = torch.cat([wk, wv], dim=0)
            bkv = torch.cat([bk, bv], dim=0)
            kv = _dit_linear(encoder_hidden_states, wkv, bkv).view(b_kv, s_kv, 2, heads, head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
    else:
        k = _dit_linear_opt(encoder_hidden_states, wk, bk, compute_bf16).view(b_kv, s_kv, heads, head_dim).transpose(1, 2)
        v = _dit_linear_opt(encoder_hidden_states, wv, bv, compute_bf16).view(b_kv, s_kv, heads, head_dim).transpose(1, 2)
    if rep_r > 1:
        q = q.view(rep_r, b_kv, t_q, heads, head_dim).permute(1, 3, 0, 2, 4).reshape(b_kv, heads, rep_r * t_q, head_dim)
    else:
        q = q.view(b_q, t_q, heads, head_dim).transpose(1, 2)

    sdpa_mask = encoder_attention_mask[:, None, None, :] if encoder_attention_mask is not None else None
    ao = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False)
    if rep_r > 1:
        ao = ao.view(b_kv, heads, rep_r, t_q, head_dim).permute(2, 0, 3, 1, 4).reshape(b_q, t_q, heads * head_dim)
    else:
        ao = ao.transpose(1, 2).reshape(b_q, t_q, heads * head_dim)
    ao = ao.to(q.dtype)
    h = _apply_dropout_add(
        _dit_linear_opt(ao, wo, bo, compute_bf16),
        hidden_states,
        dropout_p,
        has_final_dropout,
        training,
        dead_prefix_tokens,
    )

    if compute_bf16:
        nh2 = F.layer_norm(h.float(), (dim,), n3_w, n3_b, n3_eps).to(torch.bfloat16)
    else:
        nh2 = F.layer_norm(h, (dim,), n3_w, n3_b, n3_eps)
    ff = F.gelu(_dit_linear_opt(nh2, ff0_w, ff0_b, compute_bf16), approximate=gelu_approx)
    ff = _apply_dropout(ff, dropout_p, training, dead_prefix_tokens)
    ff = _dit_linear_opt(ff, ff2_w, ff2_b, compute_bf16)
    if has_ff_final_dropout:
        return _apply_dropout_add(ff, h, dropout_p, False, training, dead_prefix_tokens)
    return ff + h


def _dit_self_block_eager(
    hidden_states: torch.Tensor,
    temb: torch.Tensor,
    n1_w: torch.Tensor,
    n1_b: Optional[torch.Tensor],
    n1_norm_w: Optional[torch.Tensor],
    n1_norm_b: Optional[torch.Tensor],
    n1_eps: float,
    wq: torch.Tensor,
    bq: Optional[torch.Tensor],
    wk: torch.Tensor,
    bk: Optional[torch.Tensor],
    wv: torch.Tensor,
    bv: Optional[torch.Tensor],
    wo: torch.Tensor,
    bo: Optional[torch.Tensor],
    n3_w: Optional[torch.Tensor],
    n3_b: Optional[torch.Tensor],
    n3_eps: float,
    ff0_w: torch.Tensor,
    ff0_b: Optional[torch.Tensor],
    ff2_w: torch.Tensor,
    ff2_b: Optional[torch.Tensor],
    heads: int,
    head_dim: int,
    dropout_p: float,
    has_final_dropout: bool,
    has_ff_final_dropout: bool,
    gelu_approx: str,
    training: bool,
    compute_bf16: bool = False,
) -> torch.Tensor:
    dim = hidden_states.shape[-1]
    t_mod = _dit_linear_opt(F.silu(temb), n1_w, n1_b, compute_bf16)
    scale, shift = t_mod.chunk(2, dim=1)
    if compute_bf16:
        norm_h = (
            F.layer_norm(hidden_states.float(), (dim,), n1_norm_w, n1_norm_b, n1_eps)
            * (1.0 + scale.float()[:, None])
            + shift.float()[:, None]
        ).to(torch.bfloat16)
    else:
        norm_h = F.layer_norm(hidden_states, (dim,), n1_norm_w, n1_norm_b, n1_eps) * (1 + scale[:, None]) + shift[:, None]

    b_q, t_q, _ = norm_h.shape
    q = _dit_linear_opt(norm_h, wq, bq, compute_bf16).view(b_q, t_q, heads, head_dim).transpose(1, 2)
    k = _dit_linear_opt(norm_h, wk, bk, compute_bf16).view(b_q, t_q, heads, head_dim).transpose(1, 2)
    v = _dit_linear_opt(norm_h, wv, bv, compute_bf16).view(b_q, t_q, heads, head_dim).transpose(1, 2)
    ao = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    ao = ao.transpose(1, 2).reshape(b_q, t_q, heads * head_dim).to(q.dtype)
    ao = F.dropout(_dit_linear_opt(ao, wo, bo, compute_bf16), p=dropout_p, training=training)
    if has_final_dropout:
        ao = F.dropout(ao, p=dropout_p, training=training)
    h = ao + hidden_states

    if compute_bf16:
        nh2 = F.layer_norm(h.float(), (dim,), n3_w, n3_b, n3_eps).to(torch.bfloat16)
    else:
        nh2 = F.layer_norm(h, (dim,), n3_w, n3_b, n3_eps)
    ff = F.gelu(_dit_linear_opt(nh2, ff0_w, ff0_b, compute_bf16), approximate=gelu_approx)
    ff = F.dropout(ff, p=dropout_p, training=training)
    ff = _dit_linear_opt(ff, ff2_w, ff2_b, compute_bf16)
    if has_ff_final_dropout:
        ff = F.dropout(ff, p=dropout_p, training=training)
    return ff + h


def _dit_cross_6blocks_eager(
    hidden_states: torch.Tensor,
    temb_silu: torch.Tensor,
    encoder_attention_mask: Optional[torch.Tensor],
    heads: int,
    head_dim: int,
    n1_eps: float,
    n3_eps: float,
    dropout_p: float,
    has_final_dropout: bool,
    has_ff_final_dropout: bool,
    gelu_approx: str,
    training: bool,
    dead_prefix_tokens: int,
    compute_bf16: bool,
    vl0: torch.Tensor,
    vl1: torch.Tensor,
    vl2: torch.Tensor,
    vl3: torch.Tensor,
    vl4: torch.Tensor,
    vl5: torch.Tensor,
    *w_flat: torch.Tensor,
) -> torch.Tensor:
    vls = (vl0, vl1, vl2, vl3, vl4, vl5)
    dim = hidden_states.shape[-1]
    b_q, t_q, _ = hidden_states.shape
    b_kv, s_kv, _ = vl0.shape
    rep_r = b_q // b_kv
    sdpa_mask = encoder_attention_mask[:, None, None, :] if encoder_attention_mask is not None else None
    temb_in = temb_silu.to(torch.bfloat16) if compute_bf16 else temb_silu
    t_mods_merged = None
    if _use_merged_temb():
        if compute_bf16:
            n1_ws = [w_flat[i * 14].to(torch.bfloat16) for i in range(6)]
            n1_bs = [w_flat[i * 14 + 1].to(torch.bfloat16) for i in range(6)]
        else:
            n1_ws = [w_flat[i * 14] for i in range(6)]
            n1_bs = [w_flat[i * 14 + 1] for i in range(6)]
        t_mods_merged = _dit_linear(temb_in, torch.cat(n1_ws, dim=0), torch.cat(n1_bs, dim=0)).view(b_q, 6, 2, dim)
    h = hidden_states
    for i in range(6):
        o = i * 14
        n1_w, n1_b, wq, bq, wk, bk, wv, bv, wo, bo, ff0_w, ff0_b, ff2_w, ff2_b = w_flat[o : o + 14]
        if t_mods_merged is not None:
            scale = t_mods_merged[:, i, 0, :]
            shift = t_mods_merged[:, i, 1, :]
        else:
            t_mod = _dit_linear_opt(temb_in, n1_w, n1_b, compute_bf16)
            scale, shift = t_mod.chunk(2, dim=1)
        if compute_bf16:
            norm_h = (
                F.layer_norm(h.float(), (dim,), None, None, n1_eps)
                * (1.0 + scale.float()[:, None])
                + shift.float()[:, None]
            ).to(torch.bfloat16)
        else:
            norm_h = F.layer_norm(h, (dim,), None, None, n1_eps) * (1 + scale[:, None]) + shift[:, None]

        q = _dit_linear_opt(norm_h, wq, bq, compute_bf16)
        if compute_bf16:
            wkv = torch.cat([wk.to(torch.bfloat16), wv.to(torch.bfloat16)], dim=0)
            bkv = torch.cat([bk.to(torch.bfloat16), bv.to(torch.bfloat16)], dim=0)
            vl_i = vls[i] if vls[i].dtype == torch.bfloat16 else vls[i].to(torch.bfloat16)
            kv = _dit_linear(vl_i, wkv, bkv).view(b_kv, s_kv, 2, heads, head_dim)
        else:
            wkv = torch.cat([wk, wv], dim=0)
            bkv = torch.cat([bk, bv], dim=0)
            kv = _dit_linear(vls[i], wkv, bkv).view(b_kv, s_kv, 2, heads, head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        if rep_r > 1:
            q = q.view(rep_r, b_kv, t_q, heads, head_dim).permute(1, 3, 0, 2, 4).reshape(b_kv, heads, rep_r * t_q, head_dim)
        else:
            q = q.view(b_q, t_q, heads, head_dim).transpose(1, 2)

        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False)
        if rep_r > 1:
            ao = ao.view(b_kv, heads, rep_r, t_q, head_dim).permute(2, 0, 3, 1, 4).reshape(b_q, t_q, heads * head_dim)
        else:
            ao = ao.transpose(1, 2).reshape(b_q, t_q, heads * head_dim)
        ao = ao.to(q.dtype)
        h = _apply_dropout_add(
            _dit_linear_opt(ao, wo, bo, compute_bf16),
            h,
            dropout_p,
            has_final_dropout,
            training,
            dead_prefix_tokens,
        )

        if compute_bf16:
            nh2 = F.layer_norm(h.float(), (dim,), None, None, n3_eps).to(torch.bfloat16)
        else:
            nh2 = F.layer_norm(h, (dim,), None, None, n3_eps)
        ff = F.gelu(_dit_linear_opt(nh2, ff0_w, ff0_b, compute_bf16), approximate=gelu_approx)
        ff = _apply_dropout(ff, dropout_p, training, dead_prefix_tokens)
        ff = _dit_linear_opt(ff, ff2_w, ff2_b, compute_bf16)
        if has_ff_final_dropout:
            h = _apply_dropout_add(ff, h, dropout_p, False, training, dead_prefix_tokens)
        else:
            h = ff + h
    return h


class _FusedCastPackFP32ToBF16Fn(torch.autograd.Function):
    """Single multi-tensor FP32<->BF16 cast+pack for DiT chunk6 blocks via torch._foreach_copy_.

    Replaces ~500 per-tensor FP32->BF16 weight casts + 36 cat([wk, wv]) + 6 cat(n1_ws) in forward
    and ~500 per-tensor BF16->FP32 grad casts in backward with 1 multi-tensor _foreach_copy_ each,
    while keeping all FP32 master parameters, FP32 gradients, and 8-byte alignment intact.
    """

    @staticmethod
    def forward(ctx, plan, *fp32_params):
        total_el, param_slices, out_slices, out_splits, triton_pack = plan
        dev = fp32_params[0].device
        bf16_buf = torch.empty((total_el,), device=dev, dtype=torch.bfloat16)
        if triton_pack is not None:
            src_ptrs, chunk_tidx, chunk_src_off, chunk_dst_off, chunk_len, num_chunks, CHUNK_EL, BLOCK_EL = triton_pack
            _triton_pack_fp32_to_bf16_kernel[(num_chunks,)](
                src_ptrs,
                chunk_tidx,
                chunk_src_off,
                chunk_dst_off,
                chunk_len,
                bf16_buf,
                CHUNK_EL=CHUNK_EL,
                BLOCK_EL=BLOCK_EL,
                num_warps=8,
            )
        else:
            dst_views = [bf16_buf[off : off + n].view(shp) for off, n, shp in param_slices]
            torch._foreach_copy_(dst_views, fp32_params)
        ctx.plan = plan
        return tuple(bf16_buf[off : off + n].view(shp) for off, n, shp in out_slices)

    @staticmethod
    def backward(ctx, *grad_outs):
        total_el, param_slices, _, out_splits, _ = ctx.plan
        dev = None
        for g in grad_outs:
            if g is not None:
                dev = g.device
                break
        if dev is None:
            return (None, *([None] * len(param_slices)))
        src_bf16 = []
        dst_fp32 = []
        fp32_grad_buf = torch.empty((total_el,), device=dev, dtype=torch.float32)
        p_idx = 0
        out_grads = [None] * len(param_slices)
        for g, n_sp in zip(grad_outs, out_splits):
            if g is None:
                p_idx += n_sp
                continue
            parts = (g,) if n_sp == 1 else g.chunk(n_sp, dim=0)
            for part in parts:
                off, n, shp = param_slices[p_idx]
                dst = fp32_grad_buf[off : off + n].view(shp)
                src_bf16.append(part)
                dst_fp32.append(dst)
                out_grads[p_idx] = dst
                p_idx += 1
        if dst_fp32:
            torch._foreach_copy_(dst_fp32, src_bf16)
        return (None, *out_grads)


def _dit_cross_6blocks_prepacked_bf16_eager(
    hidden_states: torch.Tensor,
    temb_silu_bf16: torch.Tensor,
    encoder_attention_mask: Optional[torch.Tensor],
    heads: int,
    head_dim: int,
    n1_eps: float,
    n3_eps: float,
    dropout_p: float,
    has_final_dropout: bool,
    has_ff_final_dropout: bool,
    gelu_approx: str,
    training: bool,
    dead_prefix_tokens: int,
    vl0: torch.Tensor,
    vl1: torch.Tensor,
    vl2: torch.Tensor,
    vl3: torch.Tensor,
    vl4: torch.Tensor,
    vl5: torch.Tensor,
    n1_w_merged: torch.Tensor,
    n1_b_merged: torch.Tensor,
    *w_flat: torch.Tensor,
) -> torch.Tensor:
    vls = (vl0, vl1, vl2, vl3, vl4, vl5)
    dim = hidden_states.shape[-1]
    b_q, t_q, _ = hidden_states.shape
    b_kv, s_kv, _ = vl0.shape
    rep_r = b_q // b_kv
    sdpa_mask = encoder_attention_mask[:, None, None, :] if encoder_attention_mask is not None else None
    t_mods_merged = _dit_linear(temb_silu_bf16, n1_w_merged, n1_b_merged).view(b_q, 6, 2, dim)
    h = hidden_states
    for i in range(6):
        o = i * 10
        wq, bq, wkv, bkv, wo, bo, ff0_w, ff0_b, ff2_w, ff2_b = w_flat[o : o + 10]
        scale = t_mods_merged[:, i, 0, :]
        shift = t_mods_merged[:, i, 1, :]
        norm_h = (
            F.layer_norm(h.float(), (dim,), None, None, n1_eps)
            * (1.0 + scale.float()[:, None])
            + shift.float()[:, None]
        ).to(torch.bfloat16)

        q = _dit_linear(norm_h, wq, bq)
        kv = _dit_linear(vls[i], wkv, bkv).view(b_kv, s_kv, 2, heads, head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        if rep_r > 1:
            q = q.view(rep_r, b_kv, t_q, heads, head_dim).permute(1, 3, 0, 2, 4).reshape(b_kv, heads, rep_r * t_q, head_dim)
        else:
            q = q.view(b_q, t_q, heads, head_dim).transpose(1, 2)

        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False)
        if rep_r > 1:
            ao = ao.view(b_kv, heads, rep_r, t_q, head_dim).permute(2, 0, 3, 1, 4).reshape(b_q, t_q, heads * head_dim)
        else:
            ao = ao.transpose(1, 2).reshape(b_q, t_q, heads * head_dim)
        ao = ao.to(q.dtype)
        h = _apply_dropout_add(
            _dit_linear(ao, wo, bo),
            h,
            dropout_p,
            has_final_dropout,
            training,
            dead_prefix_tokens,
        )

        nh2 = F.layer_norm(h.float(), (dim,), None, None, n3_eps).to(torch.bfloat16)
        ff = F.gelu(_dit_linear(nh2, ff0_w, ff0_b), approximate=gelu_approx)
        ff = _apply_dropout(ff, dropout_p, training, dead_prefix_tokens)
        ff = _dit_linear(ff, ff2_w, ff2_b)
        if has_ff_final_dropout:
            h = _apply_dropout_add(ff, h, dropout_p, False, training, dead_prefix_tokens)
        else:
            h = ff + h
    return h


_COMPILED_DIT_CROSS_BLOCK = None
_COMPILED_DIT_SELF_BLOCK = None
_COMPILED_DIT_CROSS_6BLOCKS = None
_COMPILED_DIT_CROSS_6BLOCKS_PREPACKED_BF16 = None


def _get_compiled_dit_fns():
    global _COMPILED_DIT_CROSS_BLOCK, _COMPILED_DIT_SELF_BLOCK, _COMPILED_DIT_CROSS_6BLOCKS
    global _COMPILED_DIT_CROSS_6BLOCKS_PREPACKED_BF16
    if _COMPILED_DIT_CROSS_BLOCK is None:
        _configure_dit_linear_and_temb()
        torch._dynamo.config.cache_size_limit = max(64, getattr(torch._dynamo.config, "cache_size_limit", 8))
        # Preserve exact ATen CUDA dropout RNG parity with eager training (lossless CRN pairing)
        torch._inductor.config.fallback_random = True
        _COMPILED_DIT_CROSS_BLOCK = torch.compile(_dit_cross_block_eager)
        _COMPILED_DIT_SELF_BLOCK = torch.compile(_dit_self_block_eager)
        _COMPILED_DIT_CROSS_6BLOCKS = torch.compile(_dit_cross_6blocks_eager)
        _COMPILED_DIT_CROSS_6BLOCKS_PREPACKED_BF16 = torch.compile(_dit_cross_6blocks_prepacked_bf16_eager)
    return _COMPILED_DIT_CROSS_BLOCK, _COMPILED_DIT_SELF_BLOCK


def _get_compiled_dit_chunk6_fn():
    _get_compiled_dit_fns()
    return _COMPILED_DIT_CROSS_6BLOCKS


def _get_compiled_dit_chunk6_prepacked_bf16_fn():
    _get_compiled_dit_fns()
    return _COMPILED_DIT_CROSS_6BLOCKS_PREPACKED_BF16


class DedupCrossAttnProcessor2_0:
    """Lossless SDPA processor supporting deduplicated K/V across repeated diffusion steps.

    When cross-attention receives ``hidden_states`` of shape ``(R * B, T_q, D)`` and
    unrepeated ``encoder_hidden_states`` of shape ``(B, S_kv, D_enc)`` (ordered as
    ``tensor.repeat(R, 1, 1)``, i.e. ``(R, B, ...)``), K and V projections are computed
    once on ``(B, S_kv, D_enc)`` and Q is folded to ``(B, H, R * T_q, D_h)`` before SDPA.
    This is mathematically identical to repeating K/V ``R`` times while cutting K/V GEMM
    FLOPs and memory traffic by ``R``x.
    """

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size_4d, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size_4d, channel, height * width).transpose(1, 2)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        b_q, t_q, _ = hidden_states.shape
        is_cross = encoder_hidden_states is not None
        if not is_cross:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        b_kv, s_kv, _ = encoder_hidden_states.shape
        repeat_r = b_q // b_kv if (is_cross and b_q != b_kv and b_q % b_kv == 0) else 1

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        if repeat_r > 1:
            query = (
                query.view(repeat_r, b_kv, t_q, attn.heads, head_dim)
                .permute(1, 3, 0, 2, 4)
                .reshape(b_kv, attn.heads, repeat_r * t_q, head_dim)
            )
        else:
            query = query.view(b_q, t_q, attn.heads, head_dim).transpose(1, 2)

        key = key.view(b_kv, s_kv, attn.heads, head_dim).transpose(1, 2)
        value = value.view(b_kv, s_kv, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        sdpa_mask = None
        if attention_mask is not None:
            if attention_mask.ndim == 2 and attention_mask.shape[0] == b_kv and attention_mask.shape[1] == s_kv:
                sdpa_mask = attention_mask[:, None, None, :]
            elif attention_mask.ndim == 4:
                sdpa_mask = attention_mask
            else:
                prepared = attn.prepare_attention_mask(attention_mask, s_kv, b_kv)
                sdpa_mask = prepared.view(b_kv, attn.heads, -1, prepared.shape[-1])

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False
        )

        if repeat_r > 1:
            hidden_states = (
                hidden_states.view(b_kv, attn.heads, repeat_r, t_q, head_dim)
                .permute(2, 0, 3, 1, 4)
                .reshape(b_q, t_q, attn.heads * head_dim)
            )
        else:
            hidden_states = hidden_states.transpose(1, 2).reshape(b_q, t_q, attn.heads * head_dim)

        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size_4d, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        # 'layer_norm', 'ada_norm', 'ada_norm_zero', 'ada_norm_single', 'ada_norm_continuous', 'layer_norm_i2vgen'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(dim, max_seq_length=num_positional_embeddings)
        else:
            self.pos_embed = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,  # @JinhuiYE original attention_mask=attention_mask
        )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    # register_to_config auto-registers constructor params into config, enabling access via self.config.xxx instead of self.xxx
    @register_to_config  # Registers passed params to config. TODO: replace with our singleton pattern, implement a mergeable @merge_param_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        # Controls self-attention interleaving:
        #   False -> legacy all-cross attention; True -> canonical interleaving.
        # Released checkpoints may come from an older repository snapshot;
        # use the checkpoint-time code/config when exact reproduction matters.
        interleave_self_attention=False,
        # Deprecated compatibility alias. The effective mode is represented by
        # interleave_self_attention after this value is applied.
        use_canonical_forward: Optional[bool] = None,
        cross_attention_dim: Optional[int] = None,
        use_alternate_vl_dit: bool = False,
        attend_text_every_n_blocks: int = 2,
        # Controls ordinary cross-attention; alternating attention always excludes padded tokens.
        use_encoder_attention_mask: bool = True,
        **kwargs,
    ):
        super().__init__()
        if use_canonical_forward is not None:
            interleave_self_attention = bool(use_canonical_forward)
        self._interleave_self_attention = bool(interleave_self_attention)
        if use_alternate_vl_dit:
            if not self._interleave_self_attention:
                raise ValueError("use_alternate_vl_dit requires interleave_self_attention=True")
            if attend_text_every_n_blocks <= 0:
                raise ValueError("attend_text_every_n_blocks must be positive")
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        # Timestep encoder
        #  self.config.compute_dtype may not exist, handle it in advance
        compute_dtype = getattr(self.config, "compute_dtype", torch.float32)
        self.timestep_encoder = (
            TimestepEncoder(  # TODO BUG: self.config.compute_dtype doesn't error during training but fails at eval
                embedding_dim=self.inner_dim, compute_dtype=compute_dtype
            )
        )

        all_blocks = []
        for idx in range(self.config.num_layers):

            use_self_attn = idx % 2 == 1 and self._interleave_self_attention
            curr_cross_attention_dim = cross_attention_dim if not use_self_attn else None

            all_blocks += [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=self.config.norm_elementwise_affine,
                    norm_eps=self.config.norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                    cross_attention_dim=curr_cross_attention_dim,
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)

        # Output blocks
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

        self._opt_dit_chunk_compile = os.environ.get("OPT_DIT_CHUNK_COMPILE", "0") == "1"
        self._opt_dit_cudagraph = os.environ.get("OPT_DIT_CUDAGRAPH", "0") == "1"
        self._opt_dit_bf16 = os.environ.get("OPT_DIT_BF16", "0") == "1"
        self._opt_dit_bf16_fused_cast = os.environ.get("OPT_DIT_BF16_FUSED_CAST", "0") == "1"
        self._dit_cg_runner = None
        self._dit_chunk6_spec = None
        self._dit_chunk6_pack_plan = None
        if os.environ.get("OPT_DIT_DEDUP_KV", "0") == "1":
            dedup_proc = DedupCrossAttnProcessor2_0()
            for blk in self.transformer_blocks:
                blk.attn1.set_processor(dedup_proc)
        if os.environ.get("OPT_DIT_COMPILE", "0") == "1":
            self._install_compiled_dit_blocks()
        if self._opt_dit_cudagraph:
            from starVLA.model.modules.cudagraph_runner import StaticModuleCUDAGraph
            self._dit_cg_runner = StaticModuleCUDAGraph(max_entries=8, warmup_calls=0)

    def _install_compiled_dit_blocks(self):
        """Install shared single-graph torch.compile paths for DiT cross- and self-attention blocks."""
        compiled_cross, compiled_self = _get_compiled_dit_fns()
        for blk in self.transformer_blocks:
            if getattr(blk, "_starvla_compiled", False):
                continue
            attn = blk.attn1
            if (
                blk.norm_type != "ada_norm"
                or blk.pos_embed is not None
                or attn.norm_cross is not None
                or attn.norm_q is not None
                or attn.norm_k is not None
                or attn.spatial_norm is not None
                or attn.group_norm is not None
                or attn.residual_connection
                or attn.rescale_output_factor != 1.0
                or not isinstance(blk.ff.net[0], DiffusersGELU)
            ):
                continue

            blk._starvla_orig_forward = blk.forward
            heads = int(attn.heads)
            head_dim = int(blk.attention_head_dim)
            dropout_p = float(blk.dropout)
            has_final_dropout = blk.final_dropout is not None
            has_ff_final_dropout = len(blk.ff.net) >= 4
            gelu_approx = str(blk.ff.net[0].approximate)
            n1_eps = float(blk.norm1.norm.eps)
            n3_eps = float(blk.norm3.eps)

            def _make_blk_fwd(_h, _hd, _dp, _hfd, _hfffd, _ga, _n1e, _n3e):
                def _fwd(
                    self_b,
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=None,
                    dead_prefix_tokens: int = 0,
                    compute_bf16: bool = False,
                ):
                    if (
                        hidden_states.device.type != "cuda"
                        or hidden_states.ndim != 3
                        or temb is None
                        or attention_mask is not None
                    ):
                        return self_b._starvla_orig_forward(
                            hidden_states,
                            attention_mask=attention_mask,
                            encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask,
                            temb=temb,
                        )
                    a = self_b.attn1
                    if encoder_hidden_states is None:
                        return compiled_self(
                            hidden_states,
                            temb,
                            self_b.norm1.linear.weight,
                            self_b.norm1.linear.bias,
                            self_b.norm1.norm.weight,
                            self_b.norm1.norm.bias,
                            _n1e,
                            a.to_q.weight,
                            a.to_q.bias,
                            a.to_k.weight,
                            a.to_k.bias,
                            a.to_v.weight,
                            a.to_v.bias,
                            a.to_out[0].weight,
                            a.to_out[0].bias,
                            self_b.norm3.weight,
                            self_b.norm3.bias,
                            _n3e,
                            self_b.ff.net[0].proj.weight,
                            self_b.ff.net[0].proj.bias,
                            self_b.ff.net[2].weight,
                            self_b.ff.net[2].bias,
                            _h,
                            _hd,
                            _dp,
                            _hfd,
                            _hfffd,
                            _ga,
                            self_b.training,
                            compute_bf16,
                        )
                    if (
                        hidden_states.shape[0] % encoder_hidden_states.shape[0] != 0
                        or (
                            encoder_attention_mask is not None
                            and (
                                encoder_attention_mask.ndim != 2
                                or encoder_attention_mask.shape[0] != encoder_hidden_states.shape[0]
                                or encoder_attention_mask.shape[1] != encoder_hidden_states.shape[1]
                            )
                        )
                    ):
                        return self_b._starvla_orig_forward(
                            hidden_states,
                            attention_mask=attention_mask,
                            encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask,
                            temb=temb,
                        )
                    return compiled_cross(
                        hidden_states,
                        encoder_hidden_states,
                        encoder_attention_mask,
                        temb,
                        self_b.norm1.linear.weight,
                        self_b.norm1.linear.bias,
                        self_b.norm1.norm.weight,
                        self_b.norm1.norm.bias,
                        _n1e,
                        a.to_q.weight,
                        a.to_q.bias,
                        a.to_k.weight,
                        a.to_k.bias,
                        a.to_v.weight,
                        a.to_v.bias,
                        a.to_out[0].weight,
                        a.to_out[0].bias,
                        self_b.norm3.weight,
                        self_b.norm3.bias,
                        _n3e,
                        self_b.ff.net[0].proj.weight,
                        self_b.ff.net[0].proj.bias,
                        self_b.ff.net[2].weight,
                        self_b.ff.net[2].bias,
                        _h,
                        _hd,
                        _dp,
                        _hfd,
                        _hfffd,
                        _ga,
                        self_b.training,
                        dead_prefix_tokens,
                        compute_bf16,
                    )

                return _fwd

            blk.forward = types.MethodType(
                _make_blk_fwd(heads, head_dim, dropout_p, has_final_dropout, has_ff_final_dropout, gelu_approx, n1_eps, n3_eps),
                blk,
            )
            blk._starvla_compiled = True

        # Optional 6-block chunked compile metadata (pure cross-attn ada_norm without affine norms)
        self._opt_dit_chunk_compile = os.environ.get("OPT_DIT_CHUNK_COMPILE", "0") == "1"
        self._dit_chunk6_spec = None
        if (
            self._opt_dit_chunk_compile
            and os.environ.get("OPT_DIT_COMPILE", "0") == "1"
            and not self._interleave_self_attention
            and not self.config.use_alternate_vl_dit
            and len(self.transformer_blocks) >= 6
            and all(getattr(b, "_starvla_compiled", False) for b in self.transformer_blocks)
        ):
            specs = set()
            ok_chunk6 = True
            for b in self.transformer_blocks:
                a = b.attn1
                if (
                    b.norm1.norm.weight is not None
                    or b.norm1.norm.bias is not None
                    or b.norm3.weight is not None
                    or b.norm3.bias is not None
                    or b.norm1.linear.bias is None
                    or a.to_q.bias is None
                    or a.to_k.bias is None
                    or a.to_v.bias is None
                    or a.to_out[0].bias is None
                    or b.ff.net[0].proj.bias is None
                    or b.ff.net[2].bias is None
                    or a.to_k.weight.shape != a.to_v.weight.shape
                ):
                    ok_chunk6 = False
                    break
                act_mod = b.ff.net[0]
                g_approx = getattr(act_mod, "approximate", "tanh")
                dp = float(a.to_out[1].p)
                hfd = b.final_dropout is not None
                hfffd = len(b.ff.net) == 4
                spec = (
                    int(a.heads),
                    int(a.inner_dim // a.heads),
                    float(b.norm1.norm.eps),
                    float(b.norm3.eps),
                    dp,
                    hfd,
                    hfffd,
                    g_approx,
                )
                specs.add(spec)
            if ok_chunk6 and len(specs) == 1:
                self._dit_chunk6_spec = next(iter(specs))

    def _get_or_build_chunk6_pack_plan(self, n_full: int):
        """Build cached static flat-buffer packing plan for chunk6 FP32->BF16 multi-tensor cast."""
        cached = getattr(self, "_dit_chunk6_pack_plan", None)
        if cached is not None and cached[0] == n_full:
            return cached[1]
        fp32_params = []
        param_slices = []
        out_slices = []
        out_splits = []
        off = 0

        def _add_group(tensors, merged_shape):
            nonlocal off
            g_start = off
            g_tot = 0
            for t in tensors:
                if t.dtype != torch.float32 or not t.is_contiguous() or (t.numel() % 8 != 0):
                    return False
                n = t.numel()
                fp32_params.append(t)
                param_slices.append((off, n, tuple(t.shape)))
                off += n
                g_tot += n
            out_slices.append((g_start, g_tot, merged_shape))
            out_splits.append(len(tensors))
            return True

        for c in range(0, n_full, 6):
            blks = self.transformer_blocks[c : c + 6]
            n1_ws = [b.norm1.linear.weight for b in blks]
            n1_bs = [b.norm1.linear.bias for b in blks]
            if not _add_group(n1_ws, (6 * n1_ws[0].shape[0], n1_ws[0].shape[1])):
                self._dit_chunk6_pack_plan = (n_full, None)
                return None
            if not _add_group(n1_bs, (6 * n1_bs[0].shape[0],)):
                self._dit_chunk6_pack_plan = (n_full, None)
                return None
            for b in blks:
                a = b.attn1
                if not _add_group([a.to_q.weight], tuple(a.to_q.weight.shape)):
                    self._dit_chunk6_pack_plan = (n_full, None)
                    return None
                if not _add_group([a.to_q.bias], tuple(a.to_q.bias.shape)):
                    self._dit_chunk6_pack_plan = (n_full, None)
                    return None
                if not _add_group([a.to_k.weight, a.to_v.weight], (2 * a.to_k.weight.shape[0], a.to_k.weight.shape[1])):
                    self._dit_chunk6_pack_plan = (n_full, None)
                    return None
                if not _add_group([a.to_k.bias, a.to_v.bias], (2 * a.to_k.bias.shape[0],)):
                    self._dit_chunk6_pack_plan = (n_full, None)
                    return None
                for t in (
                    a.to_out[0].weight,
                    a.to_out[0].bias,
                    b.ff.net[0].proj.weight,
                    b.ff.net[0].proj.bias,
                    b.ff.net[2].weight,
                    b.ff.net[2].bias,
                ):
                    if not _add_group([t], tuple(t.shape)):
                        self._dit_chunk6_pack_plan = (n_full, None)
                        return None

        triton_pack = None
        if (
            _HAS_TRITON
            and os.environ.get("OPT_DIT_BF16_TRITON_CAST", "0") == "1"
            and fp32_params
            and fp32_params[0].device.type == "cuda"
        ):
            dev = fp32_params[0].device
            CHUNK_EL = 8192
            BLOCK_EL = 1024
            tidx_l, soff_l, doff_l, len_l = [], [], [], []
            for i, (dst_base, n, _) in enumerate(param_slices):
                for s_off in range(0, n, CHUNK_EL):
                    tidx_l.append(i)
                    soff_l.append(s_off)
                    doff_l.append(dst_base + s_off)
                    len_l.append(min(CHUNK_EL, n - s_off))
            triton_pack = (
                torch.tensor([p.data_ptr() for p in fp32_params], device=dev, dtype=torch.int64),
                torch.tensor(tidx_l, device=dev, dtype=torch.int32),
                torch.tensor(soff_l, device=dev, dtype=torch.int32),
                torch.tensor(doff_l, device=dev, dtype=torch.int64),
                torch.tensor(len_l, device=dev, dtype=torch.int32),
                len(tidx_l),
                CHUNK_EL,
                BLOCK_EL,
            )

        plan = (off, tuple(param_slices), tuple(out_slices), tuple(out_splits), triton_pack)
        res = (plan, tuple(fp32_params))
        self._dit_chunk6_pack_plan = (n_full, res)
        return res

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        encoder_hidden_states: torch.Tensor,  # Shape: (B, S, D) or list of layer-wise tensors
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
        return_pre_output: bool = False,
        image_mask: Optional[torch.Tensor] = None,
        dead_prefix_tokens: int = 0,
    ):
        if (
            self._dit_cg_runner is not None
            and self.training
            and torch.is_grad_enabled()
            and not return_all_hidden_states
            and not self.config.use_alternate_vl_dit
            and hidden_states.device.type == "cuda"
            and timestep is not None
            and (dead_prefix_tokens == 0 or _use_fast_sliced_dropout())
        ):
            is_lw = isinstance(encoder_hidden_states, (list, tuple))
            has_mask = encoder_attention_mask is not None
            dyn = [hidden_states, timestep]
            if has_mask:
                dyn.append(encoder_attention_mask)
            if is_lw:
                n_enc = len(encoder_hidden_states)
                dyn.extend(encoder_hidden_states)
            else:
                n_enc = 1
                dyn.append(encoder_hidden_states)

            dev = hidden_states.device
            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            key = (
                tuple(hidden_states.shape),
                hidden_states.dtype,
                tuple(timestep.shape),
                timestep.dtype,
                is_lw,
                n_enc,
                tuple(dyn[-1].shape),
                dyn[-1].dtype,
                has_mask,
                tuple(encoder_attention_mask.shape) if has_mask else None,
                encoder_attention_mask.dtype if has_mask else None,
                bool(return_pre_output),
                int(dead_prefix_tokens),
                dev_idx,
            )
            params = getattr(self, "_starvla_cached_cg_params", None)
            if params is None:
                params = tuple(p for p in self.parameters() if p.requires_grad)
                self._starvla_cached_cg_params = params

            def _run_body(*d_args):
                h_a = d_args[0]
                t_a = d_args[1]
                off = 2
                m_a = d_args[off] if has_mask else None
                if has_mask:
                    off += 1
                enc_a = list(d_args[off:]) if is_lw else d_args[off]
                return self._forward_impl(
                    hidden_states=h_a,
                    encoder_hidden_states=enc_a,
                    timestep=t_a,
                    return_all_hidden_states=False,
                    encoder_attention_mask=m_a,
                    return_pre_output=return_pre_output,
                    image_mask=None,
                    dead_prefix_tokens=dead_prefix_tokens,
                )

            if dead_prefix_tokens > 0:
                cap_state = [None, None]  # lazily allocated [rng_buf, rng_pin] only during capture

                def _cap_enter():
                    global _ACTIVE_CG_DROPOUT_CTX
                    if cap_state[0] is None:
                        cap_state[0] = torch.zeros((3,), device=dev, dtype=torch.int64)
                        cap_state[1] = torch.zeros((3,), dtype=torch.int64, pin_memory=True)
                    prev = _ACTIVE_CG_DROPOUT_CTX
                    _ACTIVE_CG_DROPOUT_CTX = [cap_state[0], 0, 0]
                    return prev

                def _cap_exit(prev):
                    global _ACTIVE_CG_DROPOUT_CTX
                    cur = _ACTIVE_CG_DROPOUT_CTX
                    _ACTIVE_CG_DROPOUT_CTX = prev
                    return (cap_state[0], cap_state[1], int(cur[2]), dev_idx)

                def _pre_replay(meta):
                    rb, rp, adv_bytes, d_idx = meta
                    if adv_bytes > 0:
                        gen = torch.cuda.default_generators[d_idx]
                        seed = gen.initial_seed()
                        offset = gen.get_offset()
                        gen.set_offset(offset + adv_bytes)
                        rp[0] = seed & 0xFFFFFFFF
                        rp[1] = (seed >> 32) & 0xFFFFFFFF
                        rp[2] = offset >> 2
                        rb.copy_(rp, non_blocking=True)

                return self._dit_cg_runner.run(
                    key,
                    _run_body,
                    dyn,
                    params,
                    pre_replay_fn=_pre_replay,
                    capture_enter_fn=_cap_enter,
                    capture_exit_fn=_cap_exit,
                )
            else:
                return self._dit_cg_runner.run(key, _run_body, dyn, params)

        return self._forward_impl(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            return_all_hidden_states=return_all_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_pre_output=return_pre_output,
            image_mask=image_mask,
            dead_prefix_tokens=dead_prefix_tokens,
        )

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        encoder_hidden_states: torch.Tensor,  # Shape: (B, S, D) or list of layer-wise tensors
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
        return_pre_output: bool = False,
        image_mask: Optional[torch.Tensor] = None,
        dead_prefix_tokens: int = 0,
    ):
        # GR00T N1.7 alternates image and non-image conditioning across DiT cross-attention blocks.
        if self.config.use_alternate_vl_dit:
            if image_mask is None or encoder_attention_mask is None:
                raise ValueError("Alternating attention requires image_mask and encoder_attention_mask")
            # Non-image context includes text and special tokens, but neither group includes padding.
            image_attention_mask = image_mask & encoder_attention_mask
            non_image_attention_mask = (~image_mask) & encoder_attention_mask

        # Encode timesteps (always in FP32 for numerical stability)
        temb = self.timestep_encoder(timestep)

        # Process through transformer blocks - single pass through the blocks
        orig_h_dtype = hidden_states.dtype
        use_bf16 = (
            getattr(self, "_opt_dit_bf16", False)
            and hidden_states.device.type == "cuda"
            and orig_h_dtype == torch.float32
        )
        hidden_states = hidden_states.to(torch.bfloat16).contiguous() if use_bf16 else hidden_states.contiguous()
        if isinstance(encoder_hidden_states, torch.Tensor) and encoder_hidden_states.ndim == 4:
            enc_4d = encoder_hidden_states
            if use_bf16 and enc_4d.dtype != torch.bfloat16:
                enc_4d = enc_4d.to(torch.bfloat16)
            encoder_hidden_states = list(enc_4d.contiguous().unbind(0))
            is_layerwise_encoder = True
        else:
            is_layerwise_encoder = isinstance(encoder_hidden_states, (list, tuple))
            if is_layerwise_encoder:
                encoder_hidden_states = [
                    (state.to(torch.bfloat16) if (use_bf16 and state.dtype != torch.bfloat16) else state).contiguous()
                    for state in encoder_hidden_states
                ]
            else:
                if use_bf16 and encoder_hidden_states.dtype != torch.bfloat16:
                    encoder_hidden_states = encoder_hidden_states.to(torch.bfloat16)
                encoder_hidden_states = encoder_hidden_states.contiguous()

        all_hidden_states = [hidden_states]

        start_idx = 0
        # Disable any outer FP32 autocast (e.g. from QwenPI_v3/QwenGR00T) while running BF16 DiT
        # blocks so F.scaled_dot_product_attention stays in BF16 TensorCore instead of upcasting to FP32.
        with torch.amp.autocast("cuda", enabled=False) if use_bf16 else torch.amp.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"), dtype=torch.get_autocast_dtype("cuda")):
            if (
                getattr(self, "_dit_chunk6_spec", None) is not None
                and not return_all_hidden_states
                and hidden_states.device.type == "cuda"
            ):
                block_enc_mask = encoder_attention_mask if self.config.use_encoder_attention_mask else None
                ref_enc = encoder_hidden_states[0] if is_layerwise_encoder else encoder_hidden_states
                b_kv, s_kv, _ = ref_enc.shape
                mask_ok = block_enc_mask is None or (
                    block_enc_mask.ndim == 2 and block_enc_mask.shape[0] == b_kv and block_enc_mask.shape[1] == s_kv
                )
                if mask_ok and hidden_states.shape[0] % b_kv == 0:
                    temb_silu = F.silu(temb)
                    heads, head_dim, n1_eps, n3_eps, dp, hfd, hfffd, g_approx = self._dit_chunk6_spec
                    n_full = (len(self.transformer_blocks) // 6) * 6
                    use_prepacked = (
                        use_bf16
                        and getattr(self, "_opt_dit_bf16_fused_cast", False)
                        and _use_merged_temb()
                    )
                    if use_prepacked:
                        pack_info = self._get_or_build_chunk6_pack_plan(n_full)
                        if pack_info is not None:
                            pack_plan, fp32_params = pack_info
                            packed_bf16 = _FusedCastPackFP32ToBF16Fn.apply(pack_plan, *fp32_params)
                            compiled_chunk6_pp = _get_compiled_dit_chunk6_prepacked_bf16_fn()
                            temb_silu_bf16 = temb_silu.to(torch.bfloat16)
                            n_chunks = n_full // 6
                            for ch_idx in range(n_chunks):
                                c = ch_idx * 6
                                vls = (
                                    encoder_hidden_states[c : c + 6]
                                    if is_layerwise_encoder
                                    else (encoder_hidden_states,) * 6
                                )
                                base_o = ch_idx * 62
                                n1_w_m = packed_bf16[base_o]
                                n1_b_m = packed_bf16[base_o + 1]
                                w_chunk = packed_bf16[base_o + 2 : base_o + 62]
                                hidden_states = compiled_chunk6_pp(
                                    hidden_states,
                                    temb_silu_bf16,
                                    block_enc_mask,
                                    heads,
                                    head_dim,
                                    n1_eps,
                                    n3_eps,
                                    dp,
                                    hfd,
                                    hfffd,
                                    g_approx,
                                    self.training,
                                    dead_prefix_tokens,
                                    vls[0],
                                    vls[1],
                                    vls[2],
                                    vls[3],
                                    vls[4],
                                    vls[5],
                                    n1_w_m,
                                    n1_b_m,
                                    *w_chunk,
                                )
                            start_idx = n_full
                    if start_idx == 0:
                        compiled_chunk6 = _get_compiled_dit_chunk6_fn()
                        for c in range(0, n_full, 6):
                            vls = (
                                encoder_hidden_states[c : c + 6]
                                if is_layerwise_encoder
                                else (encoder_hidden_states,) * 6
                            )
                            ws = []
                            for blk in self.transformer_blocks[c : c + 6]:
                                a = blk.attn1
                                ws.extend(
                                    (
                                        blk.norm1.linear.weight,
                                        blk.norm1.linear.bias,
                                        a.to_q.weight,
                                        a.to_q.bias,
                                        a.to_k.weight,
                                        a.to_k.bias,
                                        a.to_v.weight,
                                        a.to_v.bias,
                                        a.to_out[0].weight,
                                        a.to_out[0].bias,
                                        blk.ff.net[0].proj.weight,
                                        blk.ff.net[0].proj.bias,
                                        blk.ff.net[2].weight,
                                        blk.ff.net[2].bias,
                                    )
                                )
                            hidden_states = compiled_chunk6(
                                hidden_states,
                                temb_silu,
                                block_enc_mask,
                                heads,
                                head_dim,
                                n1_eps,
                                n3_eps,
                                dp,
                                hfd,
                                hfffd,
                                g_approx,
                                self.training,
                                dead_prefix_tokens,
                                use_bf16,
                                vls[0],
                                vls[1],
                                vls[2],
                                vls[3],
                                vls[4],
                                vls[5],
                                *ws,
                            )
                        start_idx = n_full

            # Process through transformer blocks
            for idx in range(start_idx, len(self.transformer_blocks)):
                block = self.transformer_blocks[idx]
                is_comp = getattr(block, "_starvla_compiled", False)
                if idx % 2 == 1 and self._interleave_self_attention:
                    if is_comp:
                        hidden_states = block(
                            hidden_states,
                            attention_mask=None,
                            encoder_hidden_states=None,
                            encoder_attention_mask=None,
                            temb=temb,
                            compute_bf16=use_bf16,
                        )
                    elif use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            hidden_states = block(
                                hidden_states,
                                attention_mask=None,
                                encoder_hidden_states=None,
                                encoder_attention_mask=None,
                                temb=temb,
                            )
                    else:
                        hidden_states = block(
                            hidden_states,
                            attention_mask=None,
                            encoder_hidden_states=None,
                            encoder_attention_mask=None,
                            temb=temb,
                        )
                else:
                    if is_layerwise_encoder:
                        block_encoder_hidden_states = encoder_hidden_states[idx]
                    else:
                        block_encoder_hidden_states = encoder_hidden_states
                    block_encoder_attention_mask = encoder_attention_mask if self.config.use_encoder_attention_mask else None
                    if self.config.use_alternate_vl_dit:
                        # Count cross-attention blocks only: every other block is self-attention.
                        block_encoder_attention_mask = (
                            non_image_attention_mask
                            if idx % (2 * self.config.attend_text_every_n_blocks) == 0
                            else image_attention_mask
                        )
                    if is_comp:
                        hidden_states = block(
                            hidden_states,
                            attention_mask=None,
                            encoder_hidden_states=block_encoder_hidden_states,
                            encoder_attention_mask=block_encoder_attention_mask,
                            temb=temb,
                            dead_prefix_tokens=dead_prefix_tokens,
                            compute_bf16=use_bf16,
                        )
                    elif use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            hidden_states = block(
                                hidden_states,
                                attention_mask=None,
                                encoder_hidden_states=block_encoder_hidden_states,
                                encoder_attention_mask=block_encoder_attention_mask,
                                temb=temb,
                            )
                    else:
                        hidden_states = block(
                            hidden_states,
                            attention_mask=None,
                            encoder_hidden_states=block_encoder_hidden_states,
                            encoder_attention_mask=block_encoder_attention_mask,
                            temb=temb,
                        )
                all_hidden_states.append(hidden_states)

        if use_bf16 and hidden_states.dtype != orig_h_dtype:
            hidden_states = hidden_states.to(orig_h_dtype)

        if return_pre_output:
            if return_all_hidden_states:
                return hidden_states, all_hidden_states
            return hidden_states

        # Output processing
        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        if return_all_hidden_states:
            return self.proj_out_2(hidden_states), all_hidden_states
        else:
            return self.proj_out_2(hidden_states)


class SelfAttentionTransformer(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        print(
            "Total number of SelfAttentionTransformer parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        return_all_hidden_states: bool = False,
    ):
        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            hidden_states = block(hidden_states)
            all_hidden_states.append(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
