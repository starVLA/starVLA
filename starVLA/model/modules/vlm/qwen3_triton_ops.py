"""Fused deterministic Triton kernels for Qwen3-VL LLM RMSNorm, Add+RMSNorm, and QK-RMSNorm+RoPE.

Key properties:
- 100% deterministic (persistent CTA partial buffers + deterministic finalize reduction; zero atomics).
- Zero transpose/contiguous copies: QK-RMSNorm+RoPE operates in coalesced `(B, S, H, D)` layout with
  0-cost `.transpose(1, 2)` view for SDPA, and backward reads arbitrary `(s_b, s_s, s_h)` strides
  directly without calling `.contiguous()`.
- Registered via `torch.library.custom_op` + `register_fake` + `register_autograd` so they compose
  natively inside `torch.compile` and `torch.cuda.CUDAGraph` with zero graph breaks.
- Accelerates QwenPI_v3, QwenGR00T, and QwenOFT simultaneously.
"""

from typing import Tuple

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
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        M,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        out_dt = y_ptr.dtype.element_ty
        y = (x * rstd).to(out_dt) * w.to(out_dt)
        tl.store(y_ptr + base, y, mask=mask)

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        added_ptr,
        y_ptr,
        rstd_ptr,
        M,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        out_dt = y_ptr.dtype.element_ty
        r = tl.load(res_ptr + base, mask=mask, other=0.0)
        d = tl.load(delta_ptr + base, mask=mask, other=0.0)
        added = (r.to(tl.float32) + d.to(tl.float32)).to(out_dt)
        tl.store(added_ptr + base, added, mask=mask)
        xf = added.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        var = tl.sum(xf * xf, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        y = (xf * rstd).to(out_dt) * w.to(out_dt)
        tl.store(y_ptr + base, y, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_persistent_kernel(
        dy_ptr,
        d_added_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        M,
        N,
        NUM_CTAS: tl.constexpr,
        HAS_D_ADDED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
        out_dt = dx_ptr.dtype.element_ty

        row = pid
        while row < M:
            base = row * N + offs
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            acc_dw += dy * x_hat
            dy_w = dy * w
            c = tl.sum(dy_w * x_hat, axis=0) / N
            dx = (dy_w - x_hat * c) * rstd
            if HAS_D_ADDED:
                da = tl.load(d_added_ptr + base, mask=mask, other=0.0).to(tl.float32)
                dx = dx + da
            tl.store(dx_ptr + base, dx.to(out_dt), mask=mask)
            row += NUM_CTAS

        tl.store(partial_dw_ptr + pid * N + offs, acc_dw, mask=mask)

    @triton.jit
    def _reduce_partial_dw_kernel(
        partial_ptr,
        dw_ptr,
        N,
        NUM_CTAS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        col_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        col_mask = col_offs < N
        r_tile = tl.arange(0, BLOCK_R)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r0 in range(0, NUM_CTAS, BLOCK_R):
            r_idx = r0 + r_tile
            r_mask = r_idx < NUM_CTAS
            vals = tl.load(
                partial_ptr + r_idx[:, None] * N + col_offs[None, :],
                mask=r_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(vals, axis=0)
        tl.store(dw_ptr + col_offs, acc.to(dw_ptr.dtype.element_ty), mask=col_mask)

    @triton.jit
    def _qk_rmsnorm_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        S,
        cs_sb,
        cs_ss,
        H_Q: tl.constexpr,
        H_K: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        # 1 program per (b, s) token; operates in coalesced (B, S, H, D) layout
        tok = tl.program_id(0)
        b = tok // S
        s = tok - b * S
        D: tl.constexpr = HALF_D * 2

        d_offs = tl.arange(0, HALF_D)
        cs_base = b * cs_sb + s * cs_ss
        cos_lo = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
        cos_hi = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
        sin_lo = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
        sin_hi = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)

        wq_lo = tl.load(wq_ptr + d_offs).to(tl.float32)
        wq_hi = tl.load(wq_ptr + HALF_D + d_offs).to(tl.float32)
        wk_lo = tl.load(wk_ptr + d_offs).to(tl.float32)
        wk_hi = tl.load(wk_ptr + HALF_D + d_offs).to(tl.float32)

        out_dt = q_out_ptr.dtype.element_ty
        h_tile = tl.arange(0, BLOCK_H)

        for h0 in range(0, H_Q, BLOCK_H):
            h_idx = h0 + h_tile
            h_mask = h_idx < H_Q
            base = (tok * H_Q + h_idx[:, None]) * D
            x_lo = tl.load(q_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            x_hi = tl.load(q_ptr + base + HALF_D + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            var = (tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / D
            rstd = tl.rsqrt(var + eps)
            tl.store(q_rstd_ptr + tok * H_Q + h_idx, rstd, mask=h_mask)
            xn_lo = (x_lo * rstd[:, None]).to(out_dt).to(tl.float32) * wq_lo[None, :]
            xn_hi = (x_hi * rstd[:, None]).to(out_dt).to(tl.float32) * wq_hi[None, :]
            y_lo = (xn_lo * cos_lo[None, :] - xn_hi * sin_lo[None, :]).to(out_dt)
            y_hi = (xn_hi * cos_hi[None, :] + xn_lo * sin_hi[None, :]).to(out_dt)
            tl.store(q_out_ptr + base + d_offs[None, :], y_lo, mask=h_mask[:, None])
            tl.store(q_out_ptr + base + HALF_D + d_offs[None, :], y_hi, mask=h_mask[:, None])

        for h0 in range(0, H_K, BLOCK_H):
            h_idx = h0 + h_tile
            h_mask = h_idx < H_K
            base = (tok * H_K + h_idx[:, None]) * D
            x_lo = tl.load(k_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            x_hi = tl.load(k_ptr + base + HALF_D + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            var = (tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / D
            rstd = tl.rsqrt(var + eps)
            tl.store(k_rstd_ptr + tok * H_K + h_idx, rstd, mask=h_mask)
            xn_lo = (x_lo * rstd[:, None]).to(out_dt).to(tl.float32) * wk_lo[None, :]
            xn_hi = (x_hi * rstd[:, None]).to(out_dt).to(tl.float32) * wk_hi[None, :]
            y_lo = (xn_lo * cos_lo[None, :] - xn_hi * sin_lo[None, :]).to(out_dt)
            y_hi = (xn_hi * cos_hi[None, :] + xn_lo * sin_hi[None, :]).to(out_dt)
            tl.store(k_out_ptr + base + d_offs[None, :], y_lo, mask=h_mask[:, None])
            tl.store(k_out_ptr + base + HALF_D + d_offs[None, :], y_hi, mask=h_mask[:, None])

    @triton.jit
    def _qk_rmsnorm_rope_bwd_persistent_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_ptr,
        k_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        partial_dwq_ptr,
        partial_dwk_ptr,
        M_TOKS,
        S,
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        cs_sb,
        cs_ss,
        IS_DQ_CONTIG: tl.constexpr,
        IS_DK_CONTIG: tl.constexpr,
        H_Q: tl.constexpr,
        H_K: tl.constexpr,
        HALF_D: tl.constexpr,
        H_GROUPS: tl.constexpr,
        TOK_CTAS: tl.constexpr,
    ):
        # Single-warp barrier-free kernel (num_warps=1): zero __syncthreads__, warp-shuffle reductions
        pid = tl.program_id(0)
        g = pid % H_GROUPS
        t_pid = pid // H_GROUPS
        D: tl.constexpr = HALF_D * 2
        d_offs = tl.arange(0, HALF_D)
        out_dt = dq_ptr.dtype.element_ty

        hq_per_g: tl.constexpr = H_Q // H_GROUPS
        hk_per_g: tl.constexpr = H_K // H_GROUPS
        hq0 = g * hq_per_g
        hk0 = g * hk_per_g

        wq_lo = tl.load(wq_ptr + d_offs).to(tl.float32)
        wq_hi = tl.load(wq_ptr + HALF_D + d_offs).to(tl.float32)
        wk_lo = tl.load(wk_ptr + d_offs).to(tl.float32)
        wk_hi = tl.load(wk_ptr + HALF_D + d_offs).to(tl.float32)

        acc_dwq_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_dwq_hi = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_dwk_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_dwk_hi = tl.zeros((HALF_D,), dtype=tl.float32)

        tok = t_pid
        while tok < M_TOKS:
            b = tok // S
            s = tok - b * S
            cs_base = b * cs_sb + s * cs_ss
            cos_lo = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
            cos_hi = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            sin_lo = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
            sin_hi = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)

            for dh in range(hq_per_g):
                h = hq0 + dh
                in_base = (tok * H_Q + h) * D
                if IS_DQ_CONTIG:
                    dy_base = in_base
                else:
                    dy_base = b * dq_sb + s * dq_ss + h * dq_sh
                dy_lo = tl.load(dq_out_ptr + dy_base + d_offs).to(tl.float32)
                dy_hi = tl.load(dq_out_ptr + dy_base + HALF_D + d_offs).to(tl.float32)
                dxn_lo = dy_lo * cos_lo + dy_hi * sin_hi
                dxn_hi = dy_hi * cos_hi - dy_lo * sin_lo

                x_lo = tl.load(q_ptr + in_base + d_offs).to(tl.float32)
                x_hi = tl.load(q_ptr + in_base + HALF_D + d_offs).to(tl.float32)
                rstd = tl.load(q_rstd_ptr + tok * H_Q + h).to(tl.float32)

                xh_lo = x_lo * rstd
                xh_hi = x_hi * rstd
                acc_dwq_lo += dxn_lo * xh_lo
                acc_dwq_hi += dxn_hi * xh_hi

                dw_x_lo = dxn_lo * wq_lo
                dw_x_hi = dxn_hi * wq_hi
                c = tl.sum(dw_x_lo * xh_lo + dw_x_hi * xh_hi, axis=0) / D
                tl.store(dq_ptr + in_base + d_offs, ((dw_x_lo - xh_lo * c) * rstd).to(out_dt))
                tl.store(dq_ptr + in_base + HALF_D + d_offs, ((dw_x_hi - xh_hi * c) * rstd).to(out_dt))

            for dh in range(hk_per_g):
                h = hk0 + dh
                in_base = (tok * H_K + h) * D
                if IS_DK_CONTIG:
                    dy_base = in_base
                else:
                    dy_base = b * dk_sb + s * dk_ss + h * dk_sh
                dy_lo = tl.load(dk_out_ptr + dy_base + d_offs).to(tl.float32)
                dy_hi = tl.load(dk_out_ptr + dy_base + HALF_D + d_offs).to(tl.float32)
                dxn_lo = dy_lo * cos_lo + dy_hi * sin_hi
                dxn_hi = dy_hi * cos_hi - dy_lo * sin_lo

                x_lo = tl.load(k_ptr + in_base + d_offs).to(tl.float32)
                x_hi = tl.load(k_ptr + in_base + HALF_D + d_offs).to(tl.float32)
                rstd = tl.load(k_rstd_ptr + tok * H_K + h).to(tl.float32)

                xh_lo = x_lo * rstd
                xh_hi = x_hi * rstd
                acc_dwk_lo += dxn_lo * xh_lo
                acc_dwk_hi += dxn_hi * xh_hi

                dw_x_lo = dxn_lo * wk_lo
                dw_x_hi = dxn_hi * wk_hi
                c = tl.sum(dw_x_lo * xh_lo + dw_x_hi * xh_hi, axis=0) / D
                tl.store(dk_ptr + in_base + d_offs, ((dw_x_lo - xh_lo * c) * rstd).to(out_dt))
                tl.store(dk_ptr + in_base + HALF_D + d_offs, ((dw_x_hi - xh_hi * c) * rstd).to(out_dt))

            tok += TOK_CTAS

        tl.store(partial_dwq_ptr + pid * D + d_offs, acc_dwq_lo)
        tl.store(partial_dwq_ptr + pid * D + HALF_D + d_offs, acc_dwq_hi)
        tl.store(partial_dwk_ptr + pid * D + d_offs, acc_dwk_lo)
        tl.store(partial_dwk_ptr + pid * D + HALF_D + d_offs, acc_dwk_hi)

    @triton.jit
    def _reduce_partial_qk_dw_stage1_kernel(
        partial_dwq_ptr,
        partial_dwk_ptr,
        mid_dwq_ptr,
        mid_dwk_ptr,
        D: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        SPLIT_R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # Grid = (2 * (D // BLOCK_C) * SPLIT_R,) = 128 CTAs for full SM saturation + coalesced 128B loads
        pid = tl.program_id(0)
        n_col_tiles: tl.constexpr = D // BLOCK_C
        s_idx = pid % SPLIT_R
        rem = pid // SPLIT_R
        is_k = rem >= n_col_tiles
        col_tile = rem - n_col_tiles if is_k else rem
        offs = col_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        r_tile = tl.arange(0, BLOCK_R)
        src = partial_dwk_ptr if is_k else partial_dwq_ptr
        dst = mid_dwk_ptr if is_k else mid_dwq_ptr
        rows_per_split = (NUM_CTAS + SPLIT_R - 1) // SPLIT_R
        r_start = s_idx * rows_per_split
        r_end = tl.minimum(r_start + rows_per_split, NUM_CTAS)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        r0 = r_start
        while r0 < r_end:
            r_idx = r0 + r_tile
            r_mask = r_idx < r_end
            vals = tl.load(src + r_idx[:, None] * D + offs[None, :], mask=r_mask[:, None], other=0.0)
            acc += tl.sum(vals, axis=0)
            r0 += BLOCK_R
        tl.store(dst + s_idx * D + offs, acc)

    @triton.jit
    def _reduce_partial_qk_dw_stage2_kernel(
        mid_dwq_ptr,
        mid_dwk_ptr,
        dwq_ptr,
        dwk_ptr,
        D: tl.constexpr,
        SPLIT_R: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, D)
        r_offs = tl.arange(0, SPLIT_R)
        src = mid_dwk_ptr if pid == 1 else mid_dwq_ptr
        dst = dwk_ptr if pid == 1 else dwq_ptr
        vals = tl.load(src + r_offs[:, None] * D + offs[None, :])
        acc = tl.sum(vals, axis=0)
        tl.store(dst + offs, acc.to(dst.dtype.element_ty))

    # ---- Vision Encoder LayerNorm (N=1024, M=4096) & QKV-RoPE-Split ----

    @triton.jit
    def _vis_ln_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        M,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = xc * rstd * w + b
        tl.store(y_ptr + base, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _vis_add_ln_fwd_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        b_ptr,
        added_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        M,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        out_dt = y_ptr.dtype.element_ty
        r = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + base, mask=mask, other=0.0).to(tl.float32)
        added = (r + d).to(out_dt)
        tl.store(added_ptr + base, added, mask=mask)
        xf = added.to(tl.float32)
        mean = tl.sum(xf, axis=0) / N
        xc = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = xc * rstd * w + b
        tl.store(y_ptr + base, y.to(out_dt), mask=mask)

    @triton.jit
    def _vis_ln_bwd_persistent_kernel(
        dy_ptr,
        d_added_ptr,
        x_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        partial_db_ptr,
        M,
        N,
        NUM_CTAS: tl.constexpr,
        HAS_D_ADDED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_N,), dtype=tl.float32)
        out_dt = dx_ptr.dtype.element_ty

        row = pid
        while row < M:
            base = row * N + offs
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + row).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
            acc_dw += dy * x_hat
            acc_db += dy
            dy_w = dy * w
            c1 = tl.sum(dy_w, axis=0) / N
            c2 = tl.sum(dy_w * x_hat, axis=0) / N
            dx = (dy_w - c1 - x_hat * c2) * rstd
            if HAS_D_ADDED:
                da = tl.load(d_added_ptr + base, mask=mask, other=0.0).to(tl.float32)
                dx = dx + da
            tl.store(dx_ptr + base, dx.to(out_dt), mask=mask)
            row += NUM_CTAS

        tl.store(partial_dw_ptr + pid * N + offs, acc_dw, mask=mask)
        tl.store(partial_db_ptr + pid * N + offs, acc_db, mask=mask)

    @triton.jit
    def _reduce_partial_dw_db_kernel(
        partial_dw_ptr,
        partial_db_ptr,
        dw_ptr,
        db_ptr,
        N,
        NUM_CTAS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_col_tiles = (N + BLOCK_C - 1) // BLOCK_C
        is_b = pid >= n_col_tiles
        col_tile = pid - n_col_tiles if is_b else pid
        col_offs = col_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        col_mask = col_offs < N
        r_tile = tl.arange(0, BLOCK_R)
        src = partial_db_ptr if is_b else partial_dw_ptr
        dst = db_ptr if is_b else dw_ptr
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r0 in range(0, NUM_CTAS, BLOCK_R):
            r_idx = r0 + r_tile
            r_mask = r_idx < NUM_CTAS
            vals = tl.load(
                src + r_idx[:, None] * N + col_offs[None, :],
                mask=r_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(vals, axis=0)
        tl.store(dst + col_offs, acc.to(dst.dtype.element_ty), mask=col_mask)

    @triton.jit
    def _vis_qkv_rope_fwd_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        # 1 program per token (4096 CTAs, num_warps=4): reads Q & K from qkv -> writes coalesced q_out, k_out
        # (V stays a 0-copy view of qkv[:, 2] in forward; backward packs dq, dk, dv into dqkv in one pass!)
        tok = tl.program_id(0)
        D: tl.constexpr = HALF_D * 2
        HD: tl.constexpr = H * D
        d_offs = tl.arange(0, HALF_D)
        h_offs = tl.arange(0, H)
        out_dt = q_out_ptr.dtype.element_ty

        cs_base = tok * D
        cos_lo = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
        cos_hi = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
        sin_lo = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
        sin_hi = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)

        # Q: qkv[tok, 0, h, d]
        q_in = tok * (3 * HD) + h_offs[:, None] * D
        qx_lo = tl.load(qkv_ptr + q_in + d_offs[None, :]).to(tl.float32)
        qx_hi = tl.load(qkv_ptr + q_in + HALF_D + d_offs[None, :]).to(tl.float32)
        out_base = tok * HD + h_offs[:, None] * D
        tl.store(q_out_ptr + out_base + d_offs[None, :], (qx_lo * cos_lo[None, :] - qx_hi * sin_lo[None, :]).to(out_dt))
        tl.store(q_out_ptr + out_base + HALF_D + d_offs[None, :], (qx_hi * cos_hi[None, :] + qx_lo * sin_hi[None, :]).to(out_dt))

        # K: qkv[tok, 1, h, d]
        k_in = tok * (3 * HD) + HD + h_offs[:, None] * D
        kx_lo = tl.load(qkv_ptr + k_in + d_offs[None, :]).to(tl.float32)
        kx_hi = tl.load(qkv_ptr + k_in + HALF_D + d_offs[None, :]).to(tl.float32)
        tl.store(k_out_ptr + out_base + d_offs[None, :], (kx_lo * cos_lo[None, :] - kx_hi * sin_lo[None, :]).to(out_dt))
        tl.store(k_out_ptr + out_base + HALF_D + d_offs[None, :], (kx_hi * cos_hi[None, :] + kx_lo * sin_hi[None, :]).to(out_dt))

    @triton.jit
    def _vis_qkv_rope_bwd_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        cos_ptr,
        sin_ptr,
        dqkv_ptr,
        chunk_len,
        dq_sc, dq_st, dq_sh,
        dk_sc, dk_st, dk_sh,
        dv_sc, dv_st, dv_sh,
        IS_DQ_CONTIG: tl.constexpr,
        IS_DK_CONTIG: tl.constexpr,
        IS_DV_CONTIG: tl.constexpr,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        # 1 program per token (4096 CTAs, num_warps=4): inverse RoPE + fused pack into dqkv (seq, 3*H*D)
        tok = tl.program_id(0)
        c_idx = tok // chunk_len
        t_idx = tok - c_idx * chunk_len
        D: tl.constexpr = HALF_D * 2
        HD: tl.constexpr = H * D
        d_offs = tl.arange(0, HALF_D)
        h_offs = tl.arange(0, H)
        out_dt = dqkv_ptr.dtype.element_ty

        cs_base = tok * D
        cos_lo = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
        cos_hi = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
        sin_lo = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
        sin_hi = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)

        lin_base = tok * HD + h_offs[:, None] * D

        # dQ inverse RoPE -> dqkv[tok, 0]
        q_src = lin_base if IS_DQ_CONTIG else (c_idx * dq_sc + t_idx * dq_st + h_offs[:, None] * dq_sh)
        dy_lo = tl.load(dq_ptr + q_src + d_offs[None, :]).to(tl.float32)
        dy_hi = tl.load(dq_ptr + q_src + HALF_D + d_offs[None, :]).to(tl.float32)
        q_dst = tok * (3 * HD) + h_offs[:, None] * D
        tl.store(dqkv_ptr + q_dst + d_offs[None, :], (dy_lo * cos_lo[None, :] + dy_hi * sin_hi[None, :]).to(out_dt))
        tl.store(dqkv_ptr + q_dst + HALF_D + d_offs[None, :], (dy_hi * cos_hi[None, :] - dy_lo * sin_lo[None, :]).to(out_dt))

        # dK inverse RoPE -> dqkv[tok, 1]
        k_src = lin_base if IS_DK_CONTIG else (c_idx * dk_sc + t_idx * dk_st + h_offs[:, None] * dk_sh)
        dy_lo = tl.load(dk_ptr + k_src + d_offs[None, :]).to(tl.float32)
        dy_hi = tl.load(dk_ptr + k_src + HALF_D + d_offs[None, :]).to(tl.float32)
        k_dst = tok * (3 * HD) + HD + h_offs[:, None] * D
        tl.store(dqkv_ptr + k_dst + d_offs[None, :], (dy_lo * cos_lo[None, :] + dy_hi * sin_hi[None, :]).to(out_dt))
        tl.store(dqkv_ptr + k_dst + HALF_D + d_offs[None, :], (dy_hi * cos_hi[None, :] - dy_lo * sin_lo[None, :]).to(out_dt))

        # dV -> dqkv[tok, 2]
        v_src = lin_base if IS_DV_CONTIG else (c_idx * dv_sc + t_idx * dv_st + h_offs[:, None] * dv_sh)
        v_lo = tl.load(dv_ptr + v_src + d_offs[None, :])
        v_hi = tl.load(dv_ptr + v_src + HALF_D + d_offs[None, :])
        v_dst = tok * (3 * HD) + 2 * HD + h_offs[:, None] * D
        tl.store(dqkv_ptr + v_dst + d_offs[None, :], v_lo)
        tl.store(dqkv_ptr + v_dst + HALF_D + d_offs[None, :], v_hi)


_REGISTERED = False


def _ensure_registered():
    global _REGISTERED
    if _REGISTERED or not _HAS_TRITON:
        return
    _REGISTERED = True

    # ---- 1. RMSNorm ----
    @torch.library.custom_op("starvla::qwen3_rmsnorm", mutates_args=())
    def _qwen3_rmsnorm_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        y = torch.empty_like(x_c)
        rstd = torch.empty((M,), device=x_c.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _rmsnorm_fwd_kernel[(M,)](
            x_c, w_c, y, rstd, M, N, eps, BLOCK_N=BLOCK_N, num_warps=8
        )
        return y, rstd

    @torch.library.register_fake("starvla::qwen3_rmsnorm")
    def _qwen3_rmsnorm_fake(x, weight, eps):
        N = x.shape[-1]
        M = x.numel() // N
        return torch.empty_like(x), x.new_empty((M,), dtype=torch.float32)

    @torch.library.custom_op("starvla::qwen3_rmsnorm_bwd", mutates_args=())
    def _qwen3_rmsnorm_bwd_op(
        dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_c = weight.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        dx = torch.empty_like(x_c)
        NUM_CTAS = 216 if M >= 432 else (108 if M >= 108 else max(1, M))
        partial_dw = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        dw = torch.empty_like(w_c)
        BLOCK_N = triton.next_power_of_2(N)
        _rmsnorm_bwd_persistent_kernel[(NUM_CTAS,)](
            dy_c,
            dy_c,
            x_c,
            w_c,
            rstd,
            dx,
            partial_dw,
            M,
            N,
            NUM_CTAS=NUM_CTAS,
            HAS_D_ADDED=False,
            BLOCK_N=BLOCK_N,
            num_warps=8,
        )
        BLOCK_C = 32
        _reduce_partial_dw_kernel[((N + BLOCK_C - 1) // BLOCK_C,)](
            partial_dw, dw, N, NUM_CTAS=NUM_CTAS, BLOCK_R=32, BLOCK_C=BLOCK_C, num_warps=4
        )
        return dx, dw

    @torch.library.register_fake("starvla::qwen3_rmsnorm_bwd")
    def _qwen3_rmsnorm_bwd_fake(dy, x, weight, rstd):
        return torch.empty_like(x), torch.empty_like(weight)

    def _rmsnorm_setup(ctx, inputs, output):
        x, weight, _ = inputs
        _, rstd = output
        ctx.save_for_backward(x, weight, rstd)

    def _rmsnorm_bwd(ctx, dy, _drstd):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = torch.ops.starvla.qwen3_rmsnorm_bwd(dy, x, weight, rstd)
        return dx, dw, None

    torch.library.register_autograd(
        "starvla::qwen3_rmsnorm", _rmsnorm_bwd, setup_context=_rmsnorm_setup
    )

    # ---- 2. Fused Residual-Add + RMSNorm ----
    @torch.library.custom_op("starvla::qwen3_add_rmsnorm", mutates_args=())
    def _qwen3_add_rmsnorm_op(
        residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_c = residual.contiguous()
        d_c = delta.contiguous()
        w_c = weight.contiguous()
        N = r_c.shape[-1]
        M = r_c.numel() // N
        added = torch.empty_like(r_c)
        y = torch.empty_like(r_c)
        rstd = torch.empty((M,), device=r_c.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _add_rmsnorm_fwd_kernel[(M,)](
            r_c, d_c, w_c, added, y, rstd, M, N, eps, BLOCK_N=BLOCK_N, num_warps=8
        )
        return added, y, rstd

    @torch.library.register_fake("starvla::qwen3_add_rmsnorm")
    def _qwen3_add_rmsnorm_fake(residual, delta, weight, eps):
        N = residual.shape[-1]
        M = residual.numel() // N
        return torch.empty_like(residual), torch.empty_like(residual), residual.new_empty((M,), dtype=torch.float32)

    @torch.library.custom_op("starvla::qwen3_add_rmsnorm_bwd", mutates_args=())
    def _qwen3_add_rmsnorm_bwd_op(
        d_added: torch.Tensor, dy: torch.Tensor, added: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        da_c = d_added.contiguous()
        dy_c = dy.contiguous()
        x_c = added.contiguous()
        w_c = weight.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        dx = torch.empty_like(x_c)
        NUM_CTAS = 216 if M >= 432 else (108 if M >= 108 else max(1, M))
        partial_dw = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        dw = torch.empty_like(w_c)
        BLOCK_N = triton.next_power_of_2(N)
        _rmsnorm_bwd_persistent_kernel[(NUM_CTAS,)](
            dy_c,
            da_c,
            x_c,
            w_c,
            rstd,
            dx,
            partial_dw,
            M,
            N,
            NUM_CTAS=NUM_CTAS,
            HAS_D_ADDED=True,
            BLOCK_N=BLOCK_N,
            num_warps=8,
        )
        BLOCK_C = 32
        _reduce_partial_dw_kernel[((N + BLOCK_C - 1) // BLOCK_C,)](
            partial_dw, dw, N, NUM_CTAS=NUM_CTAS, BLOCK_R=32, BLOCK_C=BLOCK_C, num_warps=4
        )
        return dx, dw

    @torch.library.register_fake("starvla::qwen3_add_rmsnorm_bwd")
    def _qwen3_add_rmsnorm_bwd_fake(d_added, dy, added, weight, rstd):
        return torch.empty_like(added), torch.empty_like(weight)

    def _add_rmsnorm_setup(ctx, inputs, output):
        _, _, weight, _ = inputs
        added, _, rstd = output
        ctx.save_for_backward(added, weight, rstd)

    def _add_rmsnorm_bwd(ctx, d_added, dy, _drstd):
        added, weight, rstd = ctx.saved_tensors
        if d_added is None:
            dx, dw = torch.ops.starvla.qwen3_rmsnorm_bwd(dy, added, weight, rstd)
        else:
            dx, dw = torch.ops.starvla.qwen3_add_rmsnorm_bwd(d_added, dy, added, weight, rstd)
        return dx, dx, dw, None

    torch.library.register_autograd(
        "starvla::qwen3_add_rmsnorm", _add_rmsnorm_bwd, setup_context=_add_rmsnorm_setup
    )

    # ---- 3. Fused QK-RMSNorm + RoPE (coalesced (B, S, H, D) layout, 0-copy transpose view) ----
    @torch.library.custom_op("starvla::qwen3_qk_rmsnorm_rope", mutates_args=())
    def _qwen3_qk_rmsnorm_rope_op(
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        wq_c = wq.contiguous()
        wk_c = wk.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, S, H_Q, D = q_c.shape
        H_K = k_c.shape[2]
        M_TOKS = B * S
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        q_rstd = torch.empty((B, S, H_Q), device=q_c.device, dtype=torch.float32)
        k_rstd = torch.empty((B, S, H_K), device=k_c.device, dtype=torch.float32)
        cs_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        cs_ss = cos_c.stride(1)
        HALF_D = D // 2
        BLOCK_H = 8
        _qk_rmsnorm_rope_fwd_kernel[(M_TOKS,)](
            q_c,
            k_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            q_rstd,
            k_rstd,
            S,
            cs_sb,
            cs_ss,
            H_Q=H_Q,
            H_K=H_K,
            HALF_D=HALF_D,
            BLOCK_H=BLOCK_H,
            eps=eps,
            num_warps=4,
        )
        return q_out, k_out, q_rstd, k_rstd

    @torch.library.register_fake("starvla::qwen3_qk_rmsnorm_rope")
    def _qwen3_qk_rmsnorm_rope_fake(q, k, wq, wk, cos, sin, eps):
        B, S, H_Q, _ = q.shape
        H_K = k.shape[2]
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            q.new_empty((B, S, H_Q), dtype=torch.float32),
            k.new_empty((B, S, H_K), dtype=torch.float32),
        )

    @torch.library.custom_op("starvla::qwen3_qk_rmsnorm_rope_bwd", mutates_args=())
    def _qwen3_qk_rmsnorm_rope_bwd_op(
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_rstd: torch.Tensor,
        k_rstd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Accept arbitrary (B, S, H, D) strides as long as head_dim is contiguous (zero transpose copy!)
        dq_in = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
        dk_in = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
        q_c = q.contiguous()
        k_c = k.contiguous()
        wq_c = wq.contiguous()
        wk_c = wk.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, S, H_Q, D = q_c.shape
        H_K = k_c.shape[2]
        M_TOKS = B * S
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        H_GROUPS = 4 if (H_Q % 4 == 0 and H_K % 4 == 0) else 1
        TOK_CTAS = min(M_TOKS, max(1, 2432 // H_GROUPS))
        NUM_CTAS = TOK_CTAS * H_GROUPS
        partial_dwq = torch.empty((NUM_CTAS, D), device=q_c.device, dtype=torch.float32)
        partial_dwk = torch.empty((NUM_CTAS, D), device=k_c.device, dtype=torch.float32)
        dwq = torch.empty_like(wq_c)
        dwk = torch.empty_like(wk_c)
        cs_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        cs_ss = cos_c.stride(1)
        HALF_D = D // 2
        is_dq_contig = dq_in.is_contiguous()
        is_dk_contig = dk_in.is_contiguous()
        _qk_rmsnorm_rope_bwd_persistent_kernel[(NUM_CTAS,)](
            dq_in,
            dk_in,
            q_c,
            k_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q_rstd,
            k_rstd,
            dq,
            dk,
            partial_dwq,
            partial_dwk,
            M_TOKS,
            S,
            dq_in.stride(0),
            dq_in.stride(1),
            dq_in.stride(2),
            dk_in.stride(0),
            dk_in.stride(1),
            dk_in.stride(2),
            cs_sb,
            cs_ss,
            IS_DQ_CONTIG=is_dq_contig,
            IS_DK_CONTIG=is_dk_contig,
            H_Q=H_Q,
            H_K=H_K,
            HALF_D=HALF_D,
            H_GROUPS=H_GROUPS,
            TOK_CTAS=TOK_CTAS,
            num_warps=1,
        )
        SPLIT_R = 16
        BLOCK_C = 32
        mid_dwq = torch.empty((SPLIT_R, D), device=q_c.device, dtype=torch.float32)
        mid_dwk = torch.empty((SPLIT_R, D), device=k_c.device, dtype=torch.float32)
        _reduce_partial_qk_dw_stage1_kernel[(2 * (D // BLOCK_C) * SPLIT_R,)](
            partial_dwq,
            partial_dwk,
            mid_dwq,
            mid_dwk,
            D=D,
            NUM_CTAS=NUM_CTAS,
            SPLIT_R=SPLIT_R,
            BLOCK_R=32,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        _reduce_partial_qk_dw_stage2_kernel[(2,)](
            mid_dwq, mid_dwk, dwq, dwk, D=D, SPLIT_R=SPLIT_R, num_warps=4
        )
        return dq, dk, dwq, dwk

    @torch.library.register_fake("starvla::qwen3_qk_rmsnorm_rope_bwd")
    def _qwen3_qk_rmsnorm_rope_bwd_fake(dq_out, dk_out, q, k, wq, wk, cos, sin, q_rstd, k_rstd):
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(wq),
            torch.empty_like(wk),
        )

    def _qk_setup(ctx, inputs, output):
        q, k, wq, wk, cos, sin, _ = inputs
        _, _, q_rstd, k_rstd = output
        ctx.save_for_backward(q, k, wq, wk, cos, sin, q_rstd, k_rstd)

    def _qk_bwd(ctx, dq_out, dk_out, _dqr, _dkr):
        q, k, wq, wk, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        dq, dk, dwq, dwk = torch.ops.starvla.qwen3_qk_rmsnorm_rope_bwd(
            dq_out, dk_out, q, k, wq, wk, cos, sin, q_rstd, k_rstd
        )
        return dq, dk, dwq, dwk, None, None, None

    torch.library.register_autograd(
        "starvla::qwen3_qk_rmsnorm_rope", _qk_bwd, setup_context=_qk_setup
    )

    # ---- 4. Vision LayerNorm + Add+LayerNorm ----
    @torch.library.custom_op("starvla::qwen3_vis_ln", mutates_args=())
    def _qwen3_vis_ln_op(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        y = torch.empty_like(x_c)
        mean = torch.empty((M,), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=x_c.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _vis_ln_fwd_kernel[(M,)](
            x_c, w_c, b_c, y, mean, rstd, M, N, eps, BLOCK_N=BLOCK_N, num_warps=4
        )
        return y, mean, rstd

    @torch.library.register_fake("starvla::qwen3_vis_ln")
    def _qwen3_vis_ln_fake(x, weight, bias, eps):
        M = x.numel() // x.shape[-1]
        return (
            torch.empty_like(x),
            x.new_empty((M,), dtype=torch.float32),
            x.new_empty((M,), dtype=torch.float32),
        )

    @torch.library.custom_op("starvla::qwen3_vis_ln_bwd", mutates_args=())
    def _qwen3_vis_ln_bwd_op(
        dy: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_c = weight.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        dx = torch.empty_like(x_c)
        NUM_CTAS = 432 if M >= 864 else (216 if M >= 432 else (108 if M >= 108 else max(1, M)))
        partial_dw = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        partial_db = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        dw = torch.empty_like(w_c)
        db = torch.empty_like(w_c)
        BLOCK_N = triton.next_power_of_2(N)
        _vis_ln_bwd_persistent_kernel[(NUM_CTAS,)](
            dy_c,
            dy_c,
            x_c,
            w_c,
            mean,
            rstd,
            dx,
            partial_dw,
            partial_db,
            M,
            N,
            NUM_CTAS=NUM_CTAS,
            HAS_D_ADDED=False,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        BLOCK_C = 32
        _reduce_partial_dw_db_kernel[(2 * ((N + BLOCK_C - 1) // BLOCK_C),)](
            partial_dw, partial_db, dw, db, N, NUM_CTAS=NUM_CTAS, BLOCK_R=32, BLOCK_C=BLOCK_C, num_warps=4
        )
        return dx, dw, db

    @torch.library.register_fake("starvla::qwen3_vis_ln_bwd")
    def _qwen3_vis_ln_bwd_fake(dy, x, weight, mean, rstd):
        return torch.empty_like(x), torch.empty_like(weight), torch.empty_like(weight)

    def _vis_ln_setup(ctx, inputs, output):
        x, weight, _, _ = inputs
        _, mean, rstd = output
        ctx.save_for_backward(x, weight, mean, rstd)

    def _vis_ln_bwd(ctx, dy, _dm, _dr):
        x, weight, mean, rstd = ctx.saved_tensors
        dx, dw, db = torch.ops.starvla.qwen3_vis_ln_bwd(dy, x, weight, mean, rstd)
        return dx, dw, db, None

    torch.library.register_autograd(
        "starvla::qwen3_vis_ln", _vis_ln_bwd, setup_context=_vis_ln_setup
    )

    @torch.library.custom_op("starvla::qwen3_vis_add_ln", mutates_args=())
    def _qwen3_vis_add_ln_op(
        residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_c = residual.contiguous()
        d_c = delta.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        N = r_c.shape[-1]
        M = r_c.numel() // N
        added = torch.empty_like(r_c)
        y = torch.empty_like(r_c)
        mean = torch.empty((M,), device=r_c.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=r_c.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _vis_add_ln_fwd_kernel[(M,)](
            r_c, d_c, w_c, b_c, added, y, mean, rstd, M, N, eps, BLOCK_N=BLOCK_N, num_warps=4
        )
        return added, y, mean, rstd

    @torch.library.register_fake("starvla::qwen3_vis_add_ln")
    def _qwen3_vis_add_ln_fake(residual, delta, weight, bias, eps):
        M = residual.numel() // residual.shape[-1]
        return (
            torch.empty_like(residual),
            torch.empty_like(residual),
            residual.new_empty((M,), dtype=torch.float32),
            residual.new_empty((M,), dtype=torch.float32),
        )

    @torch.library.custom_op("starvla::qwen3_vis_add_ln_bwd", mutates_args=())
    def _qwen3_vis_add_ln_bwd_op(
        d_added: torch.Tensor,
        dy: torch.Tensor,
        added: torch.Tensor,
        weight: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        da_c = d_added.contiguous()
        dy_c = dy.contiguous()
        x_c = added.contiguous()
        w_c = weight.contiguous()
        N = x_c.shape[-1]
        M = x_c.numel() // N
        dx = torch.empty_like(x_c)
        NUM_CTAS = 432 if M >= 864 else (216 if M >= 432 else (108 if M >= 108 else max(1, M)))
        partial_dw = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        partial_db = torch.empty((NUM_CTAS, N), device=x_c.device, dtype=torch.float32)
        dw = torch.empty_like(w_c)
        db = torch.empty_like(w_c)
        BLOCK_N = triton.next_power_of_2(N)
        _vis_ln_bwd_persistent_kernel[(NUM_CTAS,)](
            dy_c,
            da_c,
            x_c,
            w_c,
            mean,
            rstd,
            dx,
            partial_dw,
            partial_db,
            M,
            N,
            NUM_CTAS=NUM_CTAS,
            HAS_D_ADDED=True,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        BLOCK_C = 32
        _reduce_partial_dw_db_kernel[(2 * ((N + BLOCK_C - 1) // BLOCK_C),)](
            partial_dw, partial_db, dw, db, N, NUM_CTAS=NUM_CTAS, BLOCK_R=32, BLOCK_C=BLOCK_C, num_warps=4
        )
        return dx, dw, db

    @torch.library.register_fake("starvla::qwen3_vis_add_ln_bwd")
    def _qwen3_vis_add_ln_bwd_fake(d_added, dy, added, weight, mean, rstd):
        return torch.empty_like(added), torch.empty_like(weight), torch.empty_like(weight)

    def _vis_add_ln_setup(ctx, inputs, output):
        _, _, weight, _, _ = inputs
        added, _, mean, rstd = output
        ctx.save_for_backward(added, weight, mean, rstd)

    def _vis_add_ln_bwd(ctx, d_added, dy, _dm, _dr):
        added, weight, mean, rstd = ctx.saved_tensors
        if d_added is None:
            dx, dw, db = torch.ops.starvla.qwen3_vis_ln_bwd(dy, added, weight, mean, rstd)
        else:
            dx, dw, db = torch.ops.starvla.qwen3_vis_add_ln_bwd(d_added, dy, added, weight, mean, rstd)
        return dx, dx, dw, db, None

    torch.library.register_autograd(
        "starvla::qwen3_vis_add_ln", _vis_add_ln_bwd, setup_context=_vis_add_ln_setup
    )

    # ---- 5. Vision Fused QKV RoPE + Split (0-copy V view in fwd, 1-pass pack in bwd) ----
    @torch.library.custom_op("starvla::qwen3_vis_qkv_rope", mutates_args=())
    def _qwen3_vis_qkv_rope_op(
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_chunks: int,
        chunk_len: int,
        num_heads: int,
        head_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        qkv_c = qkv.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        seq_len = qkv_c.shape[0]
        q_out = torch.empty((n_chunks, chunk_len, num_heads, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((n_chunks, chunk_len, num_heads, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        _vis_qkv_rope_fwd_kernel[(seq_len,)](
            qkv_c, cos_c, sin_c, q_out, k_out, H=num_heads, HALF_D=head_dim // 2, num_warps=4
        )
        return q_out, k_out

    @torch.library.register_fake("starvla::qwen3_vis_qkv_rope")
    def _qwen3_vis_qkv_rope_fake(qkv, cos, sin, n_chunks, chunk_len, num_heads, head_dim):
        shp = (n_chunks, chunk_len, num_heads, head_dim)
        return qkv.new_empty(shp), qkv.new_empty(shp)

    @torch.library.custom_op("starvla::qwen3_vis_qkv_rope_bwd", mutates_args=())
    def _qwen3_vis_qkv_rope_bwd_op(
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        dq_in = dq if dq.stride(-1) == 1 else dq.contiguous()
        dk_in = dk if dk.stride(-1) == 1 else dk.contiguous()
        dv_in = dv if dv.stride(-1) == 1 else dv.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        n_chunks, chunk_len = dq_in.shape[0], dq_in.shape[1]
        seq_len = n_chunks * chunk_len
        dqkv = torch.empty((seq_len, 3 * num_heads * head_dim), device=dq_in.device, dtype=dq_in.dtype)
        _vis_qkv_rope_bwd_kernel[(seq_len,)](
            dq_in,
            dk_in,
            dv_in,
            cos_c,
            sin_c,
            dqkv,
            chunk_len,
            dq_in.stride(0), dq_in.stride(1), dq_in.stride(2),
            dk_in.stride(0), dk_in.stride(1), dk_in.stride(2),
            dv_in.stride(0), dv_in.stride(1), dv_in.stride(2),
            IS_DQ_CONTIG=dq_in.is_contiguous(),
            IS_DK_CONTIG=dk_in.is_contiguous(),
            IS_DV_CONTIG=dv_in.is_contiguous(),
            H=num_heads,
            HALF_D=head_dim // 2,
            num_warps=4,
        )
        return dqkv

    @torch.library.register_fake("starvla::qwen3_vis_qkv_rope_bwd")
    def _qwen3_vis_qkv_rope_bwd_fake(dq, dk, dv, cos, sin, num_heads, head_dim):
        seq_len = dq.shape[0] * dq.shape[1]
        return dq.new_empty((seq_len, 3 * num_heads * head_dim))


def is_available() -> bool:
    if not (_HAS_TRITON and torch.cuda.is_available()):
        return False
    _ensure_registered()
    return True


class _Qwen3RMSNormResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        y, rstd = torch.ops.starvla.qwen3_rmsnorm(x, weight, float(eps))
        ctx.save_for_backward(x, weight, rstd)
        return x.view_as(x), y

    @staticmethod
    def backward(ctx, d_res, dy):
        x, weight, rstd = ctx.saved_tensors
        if d_res is None:
            dx, dw = torch.ops.starvla.qwen3_rmsnorm_bwd(dy, x, weight, rstd)
        else:
            dx, dw = torch.ops.starvla.qwen3_add_rmsnorm_bwd(d_res, dy, x, weight, rstd)
        return dx, dw, None


def qwen3_rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y, _ = torch.ops.starvla.qwen3_rmsnorm(x, weight, float(eps))
    return y


def qwen3_rmsnorm_res_triton(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _Qwen3RMSNormResFn.apply(x, weight, float(eps))


def qwen3_add_rmsnorm_triton(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    added, y, _ = torch.ops.starvla.qwen3_add_rmsnorm(residual, delta, weight, float(eps))
    return added, y


def qwen3_qk_rmsnorm_rope_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out, _, _ = torch.ops.starvla.qwen3_qk_rmsnorm_rope(
        q, k, wq, wk, cos, sin, float(eps)
    )
    return q_out.transpose(1, 2), k_out.transpose(1, 2)


class _Qwen3VisLNResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
        y, mean, rstd = torch.ops.starvla.qwen3_vis_ln(x, weight, bias, float(eps))
        ctx.save_for_backward(x, weight, mean, rstd)
        return x.view_as(x), y

    @staticmethod
    def backward(ctx, d_res, dy):
        x, weight, mean, rstd = ctx.saved_tensors
        if d_res is None:
            dx, dw, db = torch.ops.starvla.qwen3_vis_ln_bwd(dy, x, weight, mean, rstd)
        else:
            dx, dw, db = torch.ops.starvla.qwen3_vis_add_ln_bwd(d_res, dy, x, weight, mean, rstd)
        return dx, dw, db, None


def qwen3_vis_ln_res_triton(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _Qwen3VisLNResFn.apply(x, weight, bias, float(eps))


def qwen3_vis_add_ln_triton(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    added, y, _, _ = torch.ops.starvla.qwen3_vis_add_ln(residual, delta, weight, bias, float(eps))
    return added, y


class _Qwen3VisQKVRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_chunks: int, chunk_len: int, num_heads: int, head_dim: int):
        q, k = torch.ops.starvla.qwen3_vis_qkv_rope(
            qkv, cos, sin, int(n_chunks), int(chunk_len), int(num_heads), int(head_dim)
        )
        v = qkv.view(int(n_chunks), int(chunk_len), 3, int(num_heads), int(head_dim))[:, :, 2]
        ctx.num_heads = int(num_heads)
        ctx.head_dim = int(head_dim)
        ctx.save_for_backward(cos, sin)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        dqkv = torch.ops.starvla.qwen3_vis_qkv_rope_bwd(
            dq, dk, dv, cos, sin, ctx.num_heads, ctx.head_dim
        )
        return dqkv, None, None, None, None, None, None


def qwen3_vis_qkv_rope_triton(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_chunks: int,
    chunk_len: int,
    num_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _Qwen3VisQKVRopeFn.apply(
        qkv, cos, sin, int(n_chunks), int(chunk_len), int(num_heads), int(head_dim)
    )
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
