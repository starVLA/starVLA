"""High-bandwidth uint64-packed multi-tensor Triton Fused AdamW + L2 Grad Norm.

Accelerates mixed BF16/FP32 full-parameter training across all StarVLA frameworks
(QwenPI_v3, QwenGR00T, QwenOFT) by:
  1. Packing 4 BF16 elements (or 2 FP32 elements) per uint64 load/store so Triton
     emits coalesced 64-bit/128-bit memory transactions (~1.71 TB/s on A100-80GB).
  2. Fusing gradient clipping via a single GPU-resident ``inv_clip_scale`` scalar
     loaded once per CTA (multiplication instead of per-element FP32 division in
     ``aten::_fused_adamw_``), eliminating both the 22.8 GB ``_foreach_mul_`` pass
     and the +8.7 ms per-element division penalty.
  3. Computing the global L2 gradient norm with the exact same chunk table in 2
     kernel launches (zero CPU-GPU sync, zero 700-tensor ``torch.stack``).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _bf16_pair_to_fp32(u32):
        f0 = (u32 << 16).to(tl.float32, bitcast=True)
        f1 = (u32 & 0xFFFF0000).to(tl.float32, bitcast=True)
        return f0, f1

    @triton.jit
    def _fp32_pair_to_bf16_u32(f0, f1):
        b0 = f0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        b1 = f1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        return b0 | (b1 << 16)

    @triton.jit
    def _mt_norm_sq_bf16_u64_kernel(
        chunk_tidx_ptr,
        chunk_off_ptr,
        chunk_len_ptr,
        g_base_ptr,
        out_sq_ptr,
        CHUNK_U64: tl.constexpr,
        BLOCK_U64: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = tl.load(chunk_tidx_ptr + pid)
        e_off_u64 = tl.load(chunk_off_ptr + pid).to(tl.int64)
        c_len_u64 = tl.load(chunk_len_ptr + pid)
        g_base = tl.load(g_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64

        acc = tl.zeros((BLOCK_U64,), dtype=tl.float32)
        full_chunk = c_len_u64 == CHUNK_U64
        for start in range(0, CHUNK_U64, BLOCK_U64):
            offs = start + tl.arange(0, BLOCK_U64)
            if full_chunk:
                gu = tl.load(g_base + offs)
            else:
                gu = tl.load(g_base + offs, mask=offs < c_len_u64, other=0)
            g0, g1 = _bf16_pair_to_fp32((gu & 0xFFFFFFFF).to(tl.uint32))
            g2, g3 = _bf16_pair_to_fp32((gu >> 32).to(tl.uint32))
            acc += g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3
        tl.store(out_sq_ptr + pid, tl.sum(acc, axis=0))

    @triton.jit
    def _mt_norm_sq_fp32_u64_kernel(
        chunk_tidx_ptr,
        chunk_off_ptr,
        chunk_len_ptr,
        g_base_ptr,
        out_sq_ptr,
        CHUNK_U64: tl.constexpr,
        BLOCK_U64: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = tl.load(chunk_tidx_ptr + pid)
        e_off_u64 = tl.load(chunk_off_ptr + pid).to(tl.int64)
        c_len_u64 = tl.load(chunk_len_ptr + pid)
        g_base = tl.load(g_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64

        acc = tl.zeros((BLOCK_U64,), dtype=tl.float32)
        full_chunk = c_len_u64 == CHUNK_U64
        for start in range(0, CHUNK_U64, BLOCK_U64):
            offs = start + tl.arange(0, BLOCK_U64)
            if full_chunk:
                gu = tl.load(g_base + offs)
            else:
                gu = tl.load(g_base + offs, mask=offs < c_len_u64, other=0)
            g0 = (gu & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            g1 = (gu >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            acc += g0 * g0 + g1 * g1
        tl.store(out_sq_ptr + pid, tl.sum(acc, axis=0))

    @triton.jit
    def _mt_adamw_bf16_u64_kernel(
        chunk_tidx_ptr,
        chunk_off_ptr,
        chunk_len_ptr,
        p_base_ptr,
        g_base_ptr,
        m_base_ptr,
        v_base_ptr,
        lr_ptr,
        inv_scale_ptr,
        beta1,
        beta2,
        inv_bc1,
        inv_sqrt_bc2,
        eps,
        wd,
        CHUNK_U64: tl.constexpr,
        BLOCK_U64: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = tl.load(chunk_tidx_ptr + pid)
        e_off_u64 = tl.load(chunk_off_ptr + pid).to(tl.int64)
        c_len_u64 = tl.load(chunk_len_ptr + pid)

        inv_scale = tl.load(inv_scale_ptr)
        lr = tl.load(lr_ptr + t_idx)
        step_size = lr * inv_bc1
        wd_mul = 1.0 - lr * wd
        one_m_b1 = 1.0 - beta1
        one_m_b2 = 1.0 - beta2

        p_base = tl.load(p_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        g_base = tl.load(g_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        m_base = tl.load(m_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        v_base = tl.load(v_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64

        full_chunk = c_len_u64 == CHUNK_U64
        for start in range(0, CHUNK_U64, BLOCK_U64):
            offs = start + tl.arange(0, BLOCK_U64)
            mask = offs < c_len_u64
            if full_chunk:
                gu = tl.load(g_base + offs)
                mu = tl.load(m_base + offs)
                vu = tl.load(v_base + offs)
                pu = tl.load(p_base + offs)
            else:
                gu = tl.load(g_base + offs, mask=mask, other=0)
                mu = tl.load(m_base + offs, mask=mask, other=0)
                vu = tl.load(v_base + offs, mask=mask, other=0)
                pu = tl.load(p_base + offs, mask=mask, other=0)

            g0, g1 = _bf16_pair_to_fp32((gu & 0xFFFFFFFF).to(tl.uint32))
            m0, m1 = _bf16_pair_to_fp32((mu & 0xFFFFFFFF).to(tl.uint32))
            v0, v1 = _bf16_pair_to_fp32((vu & 0xFFFFFFFF).to(tl.uint32))
            p0, p1 = _bf16_pair_to_fp32((pu & 0xFFFFFFFF).to(tl.uint32))
            g0 *= inv_scale
            g1 *= inv_scale
            m0 = beta1 * m0 + one_m_b1 * g0
            m1 = beta1 * m1 + one_m_b1 * g1
            v0 = beta2 * v0 + one_m_b2 * (g0 * g0)
            v1 = beta2 * v1 + one_m_b2 * (g1 * g1)
            p0 = p0 * wd_mul - step_size * (m0 / (tl.sqrt(v0) * inv_sqrt_bc2 + eps))
            p1 = p1 * wd_mul - step_size * (m1 / (tl.sqrt(v1) * inv_sqrt_bc2 + eps))
            m_lo = _fp32_pair_to_bf16_u32(m0, m1).to(tl.uint64)
            v_lo = _fp32_pair_to_bf16_u32(v0, v1).to(tl.uint64)
            p_lo = _fp32_pair_to_bf16_u32(p0, p1).to(tl.uint64)

            g2, g3 = _bf16_pair_to_fp32((gu >> 32).to(tl.uint32))
            m2, m3 = _bf16_pair_to_fp32((mu >> 32).to(tl.uint32))
            v2, v3 = _bf16_pair_to_fp32((vu >> 32).to(tl.uint32))
            p2, p3 = _bf16_pair_to_fp32((pu >> 32).to(tl.uint32))
            g2 *= inv_scale
            g3 *= inv_scale
            m2 = beta1 * m2 + one_m_b1 * g2
            m3 = beta1 * m3 + one_m_b1 * g3
            v2 = beta2 * v2 + one_m_b2 * (g2 * g2)
            v3 = beta2 * v3 + one_m_b2 * (g3 * g3)
            p2 = p2 * wd_mul - step_size * (m2 / (tl.sqrt(v2) * inv_sqrt_bc2 + eps))
            p3 = p3 * wd_mul - step_size * (m3 / (tl.sqrt(v3) * inv_sqrt_bc2 + eps))
            m_hi = _fp32_pair_to_bf16_u32(m2, m3).to(tl.uint64)
            v_hi = _fp32_pair_to_bf16_u32(v2, v3).to(tl.uint64)
            p_hi = _fp32_pair_to_bf16_u32(p2, p3).to(tl.uint64)

            if full_chunk:
                tl.store(m_base + offs, m_lo | (m_hi << 32))
                tl.store(v_base + offs, v_lo | (v_hi << 32))
                tl.store(p_base + offs, p_lo | (p_hi << 32))
            else:
                tl.store(m_base + offs, m_lo | (m_hi << 32), mask=mask)
                tl.store(v_base + offs, v_lo | (v_hi << 32), mask=mask)
                tl.store(p_base + offs, p_lo | (p_hi << 32), mask=mask)

    @triton.jit
    def _mt_adamw_fp32_u64_kernel(
        chunk_tidx_ptr,
        chunk_off_ptr,
        chunk_len_ptr,
        p_base_ptr,
        g_base_ptr,
        m_base_ptr,
        v_base_ptr,
        lr_ptr,
        inv_scale_ptr,
        beta1,
        beta2,
        inv_bc1,
        inv_sqrt_bc2,
        eps,
        wd,
        CHUNK_U64: tl.constexpr,
        BLOCK_U64: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = tl.load(chunk_tidx_ptr + pid)
        e_off_u64 = tl.load(chunk_off_ptr + pid).to(tl.int64)
        c_len_u64 = tl.load(chunk_len_ptr + pid)

        inv_scale = tl.load(inv_scale_ptr)
        lr = tl.load(lr_ptr + t_idx)
        step_size = lr * inv_bc1
        wd_mul = 1.0 - lr * wd
        one_m_b1 = 1.0 - beta1
        one_m_b2 = 1.0 - beta2

        p_base = tl.load(p_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        g_base = tl.load(g_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        m_base = tl.load(m_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64
        v_base = tl.load(v_base_ptr + t_idx).to(tl.pointer_type(tl.uint64)) + e_off_u64

        full_chunk = c_len_u64 == CHUNK_U64
        for start in range(0, CHUNK_U64, BLOCK_U64):
            offs = start + tl.arange(0, BLOCK_U64)
            mask = offs < c_len_u64
            if full_chunk:
                gu = tl.load(g_base + offs)
                mu = tl.load(m_base + offs)
                vu = tl.load(v_base + offs)
                pu = tl.load(p_base + offs)
            else:
                gu = tl.load(g_base + offs, mask=mask, other=0)
                mu = tl.load(m_base + offs, mask=mask, other=0)
                vu = tl.load(v_base + offs, mask=mask, other=0)
                pu = tl.load(p_base + offs, mask=mask, other=0)

            g0 = (gu & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True) * inv_scale
            g1 = (gu >> 32).to(tl.uint32).to(tl.float32, bitcast=True) * inv_scale
            m0 = (mu & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            m1 = (mu >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            v0 = (vu & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            v1 = (vu >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            p0 = (pu & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            p1 = (pu >> 32).to(tl.uint32).to(tl.float32, bitcast=True)

            m0 = beta1 * m0 + one_m_b1 * g0
            m1 = beta1 * m1 + one_m_b1 * g1
            v0 = beta2 * v0 + one_m_b2 * (g0 * g0)
            v1 = beta2 * v1 + one_m_b2 * (g1 * g1)
            p0 = p0 * wd_mul - step_size * (m0 / (tl.sqrt(v0) * inv_sqrt_bc2 + eps))
            p1 = p1 * wd_mul - step_size * (m1 / (tl.sqrt(v1) * inv_sqrt_bc2 + eps))

            m_out = m0.to(tl.uint32, bitcast=True).to(tl.uint64) | (
                m1.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
            )
            v_out = v0.to(tl.uint32, bitcast=True).to(tl.uint64) | (
                v1.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
            )
            p_out = p0.to(tl.uint32, bitcast=True).to(tl.uint64) | (
                p1.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
            )
            if full_chunk:
                tl.store(m_base + offs, m_out)
                tl.store(v_base + offs, v_out)
                tl.store(p_base + offs, p_out)
            else:
                tl.store(m_base + offs, m_out, mask=mask)
                tl.store(v_base + offs, v_out, mask=mask)
                tl.store(p_base + offs, p_out, mask=mask)

    @triton.jit
    def _mt_inc_step_fp32_kernel(step_ptrs_ptr, n_tensors, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_tensors
        ptrs = tl.load(step_ptrs_ptr + offs, mask=mask, other=0)
        f_ptrs = ptrs.to(tl.pointer_type(tl.float32))
        vals = tl.load(f_ptrs, mask=mask, other=0.0)
        tl.store(f_ptrs, vals + 1.0, mask=mask)


class _DtypeBucket:
    """Cached static chunk table + pinned pointer staging buffers for one dtype group."""

    __slots__ = (
        "is_bf16",
        "device",
        "params",
        "group_slices",
        "chunk_tidx",
        "chunk_off",
        "chunk_len",
        "num_chunks",
        "p_base_gpu",
        "m_base_gpu",
        "v_base_gpu",
        "g_base_pins",
        "_g_pin_slot",
        "g_base_gpu",
        "lr_pins",
        "_lr_pin_slot",
        "lr_gpu",
        "norm_sq_buf",
        "step_tensors",
        "state_ready",
        "_last_g_ptrs",
    )

    CHUNK_U64 = 4096
    BLOCK_U64 = 512

    def __init__(self, params_with_gidx: list[tuple[torch.nn.Parameter, int]], is_bf16: bool, device: torch.device):
        self.is_bf16 = is_bf16
        self.device = device
        self.params = [p for p, _ in params_with_gidx]
        # Store (group_idx, tensor_idx) mapping for fast LR update
        self.group_slices = [gidx for _, gidx in params_with_gidx]
        elems_per_u64 = 4 if is_bf16 else 2
        tidx_l, off_l, len_l = [], [], []
        for i, p in enumerate(self.params):
            n_u64 = p.numel() // elems_per_u64
            for off in range(0, n_u64, self.CHUNK_U64):
                tidx_l.append(i)
                off_l.append(off)
                len_l.append(min(self.CHUNK_U64, n_u64 - off))
        self.num_chunks = len(tidx_l)
        self.chunk_tidx = torch.tensor(tidx_l, device=device, dtype=torch.int32)
        self.chunk_off = torch.tensor(off_l, device=device, dtype=torch.int32)
        self.chunk_len = torch.tensor(len_l, device=device, dtype=torch.int32)
        n_p = len(self.params)
        self.p_base_gpu = torch.tensor([p.data_ptr() for p in self.params], device=device, dtype=torch.int64)
        self.m_base_gpu = None
        self.v_base_gpu = None
        self.g_base_pins = (
            torch.empty((n_p,), dtype=torch.int64, pin_memory=True),
            torch.empty((n_p,), dtype=torch.int64, pin_memory=True),
        )
        self._g_pin_slot = 0
        self.g_base_gpu = torch.empty((n_p,), device=device, dtype=torch.int64)
        self.lr_pins = (
            torch.empty((n_p,), dtype=torch.float32, pin_memory=True),
            torch.empty((n_p,), dtype=torch.float32, pin_memory=True),
        )
        self._lr_pin_slot = 0
        self.lr_gpu = torch.empty((n_p,), device=device, dtype=torch.float32)
        self.norm_sq_buf = torch.empty((self.num_chunks,), device=device, dtype=torch.float32)
        self.step_tensors: list[torch.Tensor] = []
        self.state_ready = False
        self._last_g_ptrs = None

    def ensure_state(self, opt: torch.optim.AdamW):
        if self.state_ready:
            return
        m_ptrs = []
        v_ptrs = []
        steps = []
        for p in self.params:
            st = opt.state[p]
            if len(st) == 0:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            m_ptrs.append(st["exp_avg"].data_ptr())
            v_ptrs.append(st["exp_avg_sq"].data_ptr())
            steps.append(st["step"])
        self.m_base_gpu = torch.tensor(m_ptrs, device=self.device, dtype=torch.int64)
        self.v_base_gpu = torch.tensor(v_ptrs, device=self.device, dtype=torch.int64)
        self.step_tensors = steps
        self.state_ready = True

    def refresh_grad_ptrs(self, non_blocking: bool = True) -> bool:
        changed = self._last_g_ptrs is None
        cur_ptrs = []
        for i, p in enumerate(self.params):
            g = p.grad
            if g is None or not g.is_contiguous() or (g.data_ptr() & 7) != 0:
                return False
            ptr = g.data_ptr()
            cur_ptrs.append(ptr)
            if not changed and ptr != self._last_g_ptrs[i]:
                changed = True
        if changed:
            pin = self.g_base_pins[self._g_pin_slot]
            self._g_pin_slot ^= 1
            g_np = pin.numpy()
            for i, ptr in enumerate(cur_ptrs):
                g_np[i] = ptr
            self.g_base_gpu.copy_(pin, non_blocking=non_blocking)
            self._last_g_ptrs = tuple(cur_ptrs)
        return True

    def refresh_lrs(self, group_lrs: list[float]):
        pin = self.lr_pins[self._lr_pin_slot]
        self._lr_pin_slot ^= 1
        lr_np = pin.numpy()
        for i, gidx in enumerate(self.group_slices):
            lr_np[i] = group_lrs[gidx]
        self.lr_gpu.copy_(pin, non_blocking=True)


class TritonFusedAdamW(torch.optim.AdamW):
    """Drop-in ``torch.optim.AdamW`` subclass using uint64-packed multi-tensor Triton kernels."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._triton_inv_grad_scale: Optional[torch.Tensor] = None
        self._triton_plan = None
        self._triton_step_count = 0
        self._triton_one_gpu: Optional[torch.Tensor] = None
        self._triton_grad_ptrs_fresh = False
        self._triton_plan_validated = False
        self._opt_fast_step = os.environ.get("OPT_TRITON_ADAMW_FAST_STEP", "0") == "1"
        self._step_ptrs_gpu: Optional[torch.Tensor] = None
        self._step_ptrs_plan_id = None
        self._overlap_stream: Optional[torch.cuda.Stream] = None
        self._overlap_done_event: Optional[torch.cuda.Event] = None
        self._overlap_split = None
        self._overlap_pending = None

    def _can_use_triton_fastpath(self) -> bool:
        if not _HAS_TRITON or not torch.cuda.is_available():
            return False
        if not self.param_groups:
            return False
        g0 = self.param_groups[0]
        if g0.get("amsgrad", False) or g0.get("maximize", False) or g0.get("capturable", False):
            return False
        if getattr(self, "found_inf", None) is not None or getattr(self, "grad_scale", None) is not None:
            return False
        b0, e0, w0 = tuple(g0["betas"]), float(g0["eps"]), float(g0["weight_decay"])
        for g in self.param_groups[1:]:
            if (
                g.get("amsgrad", False)
                or g.get("maximize", False)
                or g.get("capturable", False)
                or tuple(g["betas"]) != b0
                or float(g["eps"]) != e0
                or float(g["weight_decay"]) != w0
            ):
                return False
        return True

    def _build_plan(self):
        bf16_list = []
        fp32_list = []
        tail_list = []  # (param, gidx)
        dev = None
        active_ids = []
        for gidx, g in enumerate(self.param_groups):
            for p in g["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if p.device.type != "cuda" or grad.device != p.device:
                    return None
                if dev is None:
                    dev = p.device
                elif p.device != dev:
                    return None
                active_ids.append(id(p))
                if (
                    p.dtype == torch.bfloat16
                    and grad.dtype == torch.bfloat16
                    and p.is_contiguous()
                    and grad.is_contiguous()
                    and (p.numel() % 4 == 0)
                    and (p.data_ptr() & 7) == 0
                    and (grad.data_ptr() & 7) == 0
                ):
                    bf16_list.append((p, gidx))
                elif (
                    p.dtype == torch.float32
                    and grad.dtype == torch.float32
                    and p.is_contiguous()
                    and grad.is_contiguous()
                    and (p.numel() % 2 == 0)
                    and (p.data_ptr() & 7) == 0
                    and (grad.data_ptr() & 7) == 0
                ):
                    fp32_list.append((p, gidx))
                else:
                    tail_list.append((p, gidx))
        if dev is None or (not bf16_list and not fp32_list):
            return None
        bf_bucket = _DtypeBucket(bf16_list, is_bf16=True, device=dev) if bf16_list else None
        fp_bucket = _DtypeBucket(fp32_list, is_bf16=False, device=dev) if fp32_list else None
        return {
            "device": dev,
            "active_ids": tuple(active_ids),
            "bf": bf_bucket,
            "fp": fp_bucket,
            "tail": tail_list,
        }

    def _get_or_build_plan(self):
        plan = self._triton_plan
        if plan is not None:
            # Fast verify active grad set unchanged
            cur_n = 0
            ok = True
            active_ids = plan["active_ids"]
            expected_n = len(active_ids)
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        if cur_n >= expected_n or id(p) != active_ids[cur_n]:
                            ok = False
                            break
                        cur_n += 1
                if not ok:
                    break
            if ok and cur_n == expected_n:
                return plan
        plan = self._build_plan()
        self._triton_plan = plan
        return plan

    def _get_or_build_overlap_split(self, plan, deferred_param_ids: frozenset):
        key = (id(plan), deferred_param_ids)
        cached = self._overlap_split
        if cached is not None and cached[0] == key:
            return cached[1]
        dev = plan["device"]

        def _split_bucket(bucket):
            if bucket is None:
                return None, None
            r_list, d_list = [], []
            for p, gidx in zip(bucket.params, bucket.group_slices):
                if id(p) in deferred_param_ids:
                    d_list.append((p, gidx))
                else:
                    r_list.append((p, gidx))
            r_b = _DtypeBucket(r_list, is_bf16=bucket.is_bf16, device=dev) if r_list else None
            d_b = _DtypeBucket(d_list, is_bf16=bucket.is_bf16, device=dev) if d_list else None
            return r_b, d_b

        r_bf, d_bf = _split_bucket(plan["bf"])
        r_fp, d_fp = _split_bucket(plan["fp"])
        r_tail = [(p, g) for p, g in plan["tail"] if id(p) not in deferred_param_ids]
        d_tail = [(p, g) for p, g in plan["tail"] if id(p) in deferred_param_ids]
        split = {
            "r_bf": r_bf,
            "d_bf": d_bf,
            "r_fp": r_fp,
            "d_fp": d_fp,
            "r_tail": r_tail,
            "d_tail": d_tail,
        }
        self._overlap_split = (key, split)
        return split

    @torch.no_grad()
    def start_overlap_grad_norm(self, ev_ready: torch.cuda.Event, deferred_param_ids: frozenset):
        """Launch squared L2 grad norm for all ready (non-vision/non-embed) params on a side stream."""
        self._overlap_pending = None
        plan = self._triton_plan
        if plan is None or not self._can_use_triton_fastpath():
            return
        split = self._get_or_build_overlap_split(plan, deferred_param_ids)
        r_bf = split["r_bf"]
        r_fp = split["r_fp"]
        r_tail = split["r_tail"]
        if r_bf is None and r_fp is None and not r_tail:
            return
        for p, _ in r_tail:
            if p.grad is None:
                return

        dev = plan["device"]
        if self._overlap_stream is None or self._overlap_stream.device != dev:
            self._overlap_stream = torch.cuda.Stream(device=dev)
            self._overlap_done_event = torch.cuda.Event()

        s = self._overlap_stream
        s.wait_event(ev_ready)
        with torch.cuda.stream(s):
            if r_bf is not None and not r_bf.refresh_grad_ptrs():
                return
            if r_fp is not None and not r_fp.refresh_grad_ptrs():
                return
            sq_terms = []
            if r_bf is not None:
                _mt_norm_sq_bf16_u64_kernel[(r_bf.num_chunks,)](
                    r_bf.chunk_tidx,
                    r_bf.chunk_off,
                    r_bf.chunk_len,
                    r_bf.g_base_gpu,
                    r_bf.norm_sq_buf,
                    CHUNK_U64=r_bf.CHUNK_U64,
                    BLOCK_U64=r_bf.BLOCK_U64,
                    num_warps=8,
                )
                sq_terms.append(r_bf.norm_sq_buf.sum())
            if r_fp is not None:
                _mt_norm_sq_fp32_u64_kernel[(r_fp.num_chunks,)](
                    r_fp.chunk_tidx,
                    r_fp.chunk_off,
                    r_fp.chunk_len,
                    r_fp.g_base_gpu,
                    r_fp.norm_sq_buf,
                    CHUNK_U64=r_fp.CHUNK_U64,
                    BLOCK_U64=r_fp.BLOCK_U64,
                    num_warps=8,
                )
                sq_terms.append(r_fp.norm_sq_buf.sum())
            for p, _ in r_tail:
                g = p.grad.float()
                sq_terms.append((g * g).sum())
            ready_sq = sq_terms[0]
            for t in sq_terms[1:]:
                ready_sq = ready_sq + t
            self._overlap_done_event.record(s)
        self._overlap_pending = (ready_sq, split, id(plan))

    @torch.no_grad()
    def compute_grad_norm_and_inv_scale(self, max_norm: float) -> Optional[torch.Tensor]:
        """Compute global L2 grad norm via U64 Triton kernels and return GPU ``inv_clip_scale``."""
        pending = self._overlap_pending
        self._overlap_pending = None
        if not self._can_use_triton_fastpath():
            return None
        plan = self._get_or_build_plan()
        if plan is None:
            return None
        dev = plan["device"]

        # Fast path: combine overlapped ready_sq with remaining deferred (vision + embed) params
        if pending is not None and pending[2] == id(plan):
            ready_sq, split, _ = pending
            sq_terms = []
            ok = True
            d_bf = split["d_bf"]
            if d_bf is not None:
                if d_bf.refresh_grad_ptrs():
                    _mt_norm_sq_bf16_u64_kernel[(d_bf.num_chunks,)](
                        d_bf.chunk_tidx,
                        d_bf.chunk_off,
                        d_bf.chunk_len,
                        d_bf.g_base_gpu,
                        d_bf.norm_sq_buf,
                        CHUNK_U64=d_bf.CHUNK_U64,
                        BLOCK_U64=d_bf.BLOCK_U64,
                        num_warps=8,
                    )
                    sq_terms.append(d_bf.norm_sq_buf.sum())
                else:
                    ok = False
            d_fp = split["d_fp"]
            if ok and d_fp is not None:
                if d_fp.refresh_grad_ptrs():
                    _mt_norm_sq_fp32_u64_kernel[(d_fp.num_chunks,)](
                        d_fp.chunk_tidx,
                        d_fp.chunk_off,
                        d_fp.chunk_len,
                        d_fp.g_base_gpu,
                        d_fp.norm_sq_buf,
                        CHUNK_U64=d_fp.CHUNK_U64,
                        BLOCK_U64=d_fp.BLOCK_U64,
                        num_warps=8,
                    )
                    sq_terms.append(d_fp.norm_sq_buf.sum())
                else:
                    ok = False
            if ok:
                for p, _ in split["d_tail"]:
                    if p.grad is None:
                        ok = False
                        break
                    g = p.grad.float()
                    sq_terms.append((g * g).sum())
            torch.cuda.current_stream(dev).wait_event(self._overlap_done_event)
            if ok:
                total_sq = ready_sq
                for t in sq_terms:
                    total_sq = total_sq + t
                total_norm = torch.sqrt(total_sq)
                inv_scale = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0).to(dtype=torch.float32)
                self._triton_grad_ptrs_fresh = False
                self._triton_plan_validated = True
                return inv_scale

        sq_terms = []
        bf = plan["bf"]
        if bf is not None:
            if not bf.refresh_grad_ptrs():
                return None
            _mt_norm_sq_bf16_u64_kernel[(bf.num_chunks,)](
                bf.chunk_tidx,
                bf.chunk_off,
                bf.chunk_len,
                bf.g_base_gpu,
                bf.norm_sq_buf,
                CHUNK_U64=bf.CHUNK_U64,
                BLOCK_U64=bf.BLOCK_U64,
                num_warps=8,
            )
            sq_terms.append(bf.norm_sq_buf.sum())
        fp = plan["fp"]
        if fp is not None:
            if not fp.refresh_grad_ptrs():
                return None
            _mt_norm_sq_fp32_u64_kernel[(fp.num_chunks,)](
                fp.chunk_tidx,
                fp.chunk_off,
                fp.chunk_len,
                fp.g_base_gpu,
                fp.norm_sq_buf,
                CHUNK_U64=fp.CHUNK_U64,
                BLOCK_U64=fp.BLOCK_U64,
                num_warps=8,
            )
            sq_terms.append(fp.norm_sq_buf.sum())
        for p, _ in plan["tail"]:
            g = p.grad.float()
            sq_terms.append((g * g).sum())
        if not sq_terms:
            return None
        total_sq = sq_terms[0]
        for t in sq_terms[1:]:
            total_sq = total_sq + t
        total_norm = torch.sqrt(total_sq)
        inv_scale = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0).to(dtype=torch.float32)
        self._triton_grad_ptrs_fresh = True
        self._triton_plan_validated = True
        return inv_scale

    @torch.no_grad()
    def step(self, closure=None):
        inv_scale = self._triton_inv_grad_scale
        self._overlap_pending = None
        if closure is not None or not self._can_use_triton_fastpath():
            self._triton_grad_ptrs_fresh = False
            self._triton_plan_validated = False
            if inv_scale is not None:
                # Fallback: scale grads directly if fast path unavailable
                for g in self.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad.mul_(inv_scale.to(device=p.grad.device, dtype=p.grad.dtype))
            return super().step(closure=closure)

        if self._triton_plan_validated and self._triton_plan is not None:
            plan = self._triton_plan
        else:
            plan = self._get_or_build_plan()
        self._triton_plan_validated = False
        if plan is None:
            self._triton_grad_ptrs_fresh = False
            return super().step(closure=closure)

        dev = plan["device"]
        if inv_scale is None:
            if self._triton_one_gpu is None or self._triton_one_gpu.device != dev:
                self._triton_one_gpu = torch.ones((), device=dev, dtype=torch.float32)
            inv_scale = self._triton_one_gpu

        bf = plan["bf"]
        fp = plan["fp"]
        if not self._triton_grad_ptrs_fresh:
            if bf is not None and not bf.refresh_grad_ptrs():
                return super().step(closure=closure)
            if fp is not None and not fp.refresh_grad_ptrs():
                return super().step(closure=closure)
        self._triton_grad_ptrs_fresh = False

        g0 = self.param_groups[0]
        beta1, beta2 = float(g0["betas"][0]), float(g0["betas"][1])
        eps = float(g0["eps"])
        wd = float(g0["weight_decay"])
        group_lrs = [float(g["lr"]) for g in self.param_groups]

        # Initialize state identically to torch.optim.AdamW(fused=True)
        first_init = (bf is not None and not bf.state_ready) or (fp is not None and not fp.state_ready)
        if bf is not None:
            bf.ensure_state(self)
        if fp is not None:
            fp.ensure_state(self)
        for p, _ in plan["tail"]:
            st = self.state[p]
            if len(st) == 0:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if first_init and self._triton_step_count == 0:
            ref_st = (bf.step_tensors[0] if bf is not None else fp.step_tensors[0])
            self._triton_step_count = int(ref_st.item())

        self._triton_step_count += 1
        step_num = self._triton_step_count
        inv_bc1 = 1.0 / (1.0 - (beta1 ** step_num))
        inv_sqrt_bc2 = 1.0 / ((1.0 - (beta2 ** step_num)) ** 0.5)

        all_step_tensors = []
        if bf is not None:
            bf.refresh_lrs(group_lrs)
            _mt_adamw_bf16_u64_kernel[(bf.num_chunks,)](
                bf.chunk_tidx,
                bf.chunk_off,
                bf.chunk_len,
                bf.p_base_gpu,
                bf.g_base_gpu,
                bf.m_base_gpu,
                bf.v_base_gpu,
                bf.lr_gpu,
                inv_scale,
                beta1,
                beta2,
                inv_bc1,
                inv_sqrt_bc2,
                eps,
                wd,
                CHUNK_U64=bf.CHUNK_U64,
                BLOCK_U64=bf.BLOCK_U64,
                num_warps=8,
            )
            all_step_tensors.extend(bf.step_tensors)

        if fp is not None:
            fp.refresh_lrs(group_lrs)
            _mt_adamw_fp32_u64_kernel[(fp.num_chunks,)](
                fp.chunk_tidx,
                fp.chunk_off,
                fp.chunk_len,
                fp.p_base_gpu,
                fp.g_base_gpu,
                fp.m_base_gpu,
                fp.v_base_gpu,
                fp.lr_gpu,
                inv_scale,
                beta1,
                beta2,
                inv_bc1,
                inv_sqrt_bc2,
                eps,
                wd,
                CHUNK_U64=fp.CHUNK_U64,
                BLOCK_U64=fp.BLOCK_U64,
                num_warps=8,
            )
            all_step_tensors.extend(fp.step_tensors)

        # Tiny tail params (e.g., 7-element action bias)
        for p, gidx in plan["tail"]:
            st = self.state[p]
            lr = group_lrs[gidx]
            g_f = p.grad.float() * inv_scale
            m_f = st["exp_avg"].float().mul_(beta1).add_(g_f, alpha=1.0 - beta1)
            v_f = st["exp_avg_sq"].float().mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
            st["exp_avg"].copy_(m_f)
            st["exp_avg_sq"].copy_(v_f)
            p_f = p.float().mul_(1.0 - lr * wd)
            p_f.addcdiv_(m_f, v_f.sqrt().mul_(inv_sqrt_bc2).add_(eps), value=-(lr * inv_bc1))
            p.copy_(p_f)
            all_step_tensors.append(st["step"])

        if all_step_tensors:
            if self._opt_fast_step:
                if self._step_ptrs_gpu is None or self._step_ptrs_plan_id != id(plan):
                    self._step_ptrs_gpu = torch.tensor(
                        [t.data_ptr() for t in all_step_tensors], device=dev, dtype=torch.int64
                    )
                    self._step_ptrs_plan_id = id(plan)
                n_st = self._step_ptrs_gpu.numel()
                BLOCK_ST = 256
                _mt_inc_step_fp32_kernel[((n_st + BLOCK_ST - 1) // BLOCK_ST,)](
                    self._step_ptrs_gpu, n_st, BLOCK=BLOCK_ST
                )
            else:
                torch._foreach_add_(all_step_tensors, 1.0)
        return None
