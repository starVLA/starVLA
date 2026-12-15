"""Zero-copy whole-stage CUDA Graph runner for PyTorch training modules.

Captures a module's forward pass and backward pass (`torch.autograd.grad`) into a paired
`(g_fwd, g_bwd)` CUDA Graph sharing one memory pool and one capture stream, keyed by
input shapes/dtypes/extra metadata.

Key properties:
- Zero parameter copies: module parameters live at fixed GPU addresses (updated in-place
  by AdamW).
- Zero parameter-gradient copies: `g_bwd` writes parameter gradients into static buffers
  handed directly to PyTorch's `AccumulateGrad` node (zero-copy pointer assignment when
  `p.grad is None`, exact accumulation when `p.grad is not None`).
- RNG-transparent capture: saves/restores CUDA RNG state across warmup + capture, and
  supports optional `pre_replay_fn` hooks for deterministic GPU-buffer Philox RNG updates.
- Cross-framework safe: handles partial `None` output gradients (e.g., `QwenGR00T`/`QwenOFT`
  using only `hidden_states[-1]` vs `QwenPI_v3` using all 36 layer outputs).
"""

from dataclasses import dataclass
import os
from typing import Any, Callable, Optional, Sequence, Tuple

import torch
import torch.distributed as dist


@dataclass
class _GraphEntry:
    g_fwd: torch.cuda.CUDAGraph
    g_bwd: torch.cuda.CUDAGraph
    pool: Any
    static_inputs: Tuple[torch.Tensor, ...]
    req_in_indices: Tuple[int, ...]
    static_outs: Tuple[torch.Tensor, ...]
    static_grad_outs: Tuple[torch.Tensor, ...]
    grad_is_zero: list
    static_in_grads: Tuple[Optional[torch.Tensor], ...]
    static_param_grads: Tuple[Optional[torch.Tensor], ...]
    params: Tuple[torch.Tensor, ...]
    active_param_grad_pairs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    first_grad_pair: Optional[Tuple[int, int]]
    zerocopy_grads: bool
    grad_anchor: Optional[torch.Tensor]
    single_out: bool
    meta: Any = None


class _CUDAGraphFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, entry: _GraphEntry, pre_replay_fn, post_bwd_launch_fn, n_dyn: int, *args):
        dyn_inputs = args[:n_dyn]
        with torch.no_grad():
            for s_in, x in zip(entry.static_inputs, dyn_inputs):
                s_in.copy_(x)
        if pre_replay_fn is not None:
            pre_replay_fn(entry.meta)
        entry.g_fwd.replay()
        ctx.entry = entry
        ctx.post_bwd_launch_fn = post_bwd_launch_fn
        ctx.n_dyn = n_dyn
        ctx.n_tail = len(args) - n_dyn
        # Return detached views/references bound to this autograd Function node
        return tuple(o.detach() for o in entry.static_outs)

    @staticmethod
    def backward(ctx, *grad_outs):
        entry: _GraphEntry = ctx.entry
        with torch.no_grad():
            # Guard against aliasing if caller kept p.grad pointing to static_param_grads
            # (e.g. gradient_accumulation_steps > 1 or zero_grad(set_to_none=False)).
            if entry.first_grad_pair is not None:
                p_idx, s_ptr = entry.first_grad_pair
                pg0 = entry.params[p_idx].grad
                if pg0 is not None and pg0.data_ptr() == s_ptr:
                    for p, sg in entry.active_param_grad_pairs:
                        if p.grad is not None and p.grad.data_ptr() == sg.data_ptr():
                            p.grad = p.grad.clone()
            for i, g in enumerate(grad_outs):
                if g is None:
                    if not entry.grad_is_zero[i]:
                        entry.static_grad_outs[i].zero_()
                        entry.grad_is_zero[i] = True
                else:
                    entry.static_grad_outs[i].copy_(g)
                    entry.grad_is_zero[i] = False
        ev_before = None
        if ctx.post_bwd_launch_fn is not None:
            ev_before = torch.cuda.Event()
            ev_before.record()
        entry.g_bwd.replay()
        if ctx.post_bwd_launch_fn is not None:
            ctx.post_bwd_launch_fn(ev_before)

        in_grads = [None] * ctx.n_dyn
        for idx, g_t in zip(entry.req_in_indices, entry.static_in_grads):
            if g_t is not None:
                # Clone small activation input grads so upstream in-place accumulators never alias graph pool
                in_grads[idx] = g_t.clone()

        if entry.zerocopy_grads:
            # Assign static param grads directly to p.grad (zero-copy pointer assignment),
            # bypassing PyTorch AccumulateGrad's refcount>1 DtoD clone of ~10.7 GB/step.
            with torch.no_grad():
                for p, sg in entry.active_param_grad_pairs:
                    if p.grad is None:
                        p.grad = sg
                    else:
                        p.grad.add_(sg)
            return (None, None, None, None, *in_grads, None)

        return (None, None, None, None, *in_grads, *entry.static_param_grads)


class StaticModuleCUDAGraph:
    """Caches `(g_fwd, g_bwd)` CUDA Graphs per `(shape/dtype/meta)` signature."""

    def __init__(self, max_entries: int = 8, warmup_calls: int = 1):
        self.max_entries = int(max_entries)
        self.warmup_calls = int(warmup_calls)
        self._seen: dict = {}
        self._entries: dict = {}
        self._failed_keys: set = set()

    def clear(self):
        self._seen.clear()
        self._entries.clear()
        self._failed_keys.clear()

    def run(
        self,
        key: Any,
        fn: Callable[..., Any],
        dyn_inputs: Sequence[torch.Tensor],
        params: Sequence[torch.Tensor],
        pre_replay_fn: Optional[Callable[[Any], None]] = None,
        capture_enter_fn: Optional[Callable[[], Any]] = None,
        capture_exit_fn: Optional[Callable[[Any], Any]] = None,
        post_bwd_launch_fn: Optional[Callable[[Any], None]] = None,
    ):
        dyn_inputs = tuple(dyn_inputs)
        if key in self._failed_keys:
            return fn(*dyn_inputs)

        entry = self._entries.get(key)
        if entry is None:
            seen = self._seen.get(key, 0)
            if seen < self.warmup_calls or len(self._entries) >= self.max_entries:
                self._seen[key] = seen + 1
                return fn(*dyn_inputs)
            entry = self._capture(
                key,
                fn,
                dyn_inputs,
                tuple(params),
                capture_enter_fn=capture_enter_fn,
                capture_exit_fn=capture_exit_fn,
            )
            if entry is None:
                self._failed_keys.add(key)
                return fn(*dyn_inputs)
            self._entries[key] = entry

        if entry.zerocopy_grads:
            outs = _CUDAGraphFunction.apply(
                entry, pre_replay_fn, post_bwd_launch_fn, len(dyn_inputs), *dyn_inputs, entry.grad_anchor
            )
        else:
            params_t = tuple(params)
            outs = _CUDAGraphFunction.apply(
                entry, pre_replay_fn, post_bwd_launch_fn, len(dyn_inputs), *dyn_inputs, *params_t
            )
        return outs[0] if entry.single_out else outs

    def _capture(
        self,
        key: Any,
        fn: Callable[..., Any],
        dyn_inputs: Tuple[torch.Tensor, ...],
        params: Tuple[torch.Tensor, ...],
        capture_enter_fn: Optional[Callable[[], Any]] = None,
        capture_exit_fn: Optional[Callable[[Any], Any]] = None,
    ) -> Optional[_GraphEntry]:
        dev = dyn_inputs[0].device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        saved_cuda_rng = torch.cuda.get_rng_state(dev_idx)
        saved_cpu_rng = torch.get_rng_state()

        try:
            static_inputs = tuple(
                x.detach().clone().requires_grad_(x.requires_grad) for x in dyn_inputs
            )
            req_in_indices = tuple(i for i, x in enumerate(static_inputs) if x.requires_grad)
            req_static_inputs = tuple(static_inputs[i] for i in req_in_indices)
            grad_targets = (*req_static_inputs, *params)

            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))

            # Warmup 3x on capture stream so torch.compile, cuBLAS, and cuBLASLt caches are hot on `side`
            single_out = False
            static_grad_outs = None
            with torch.cuda.stream(side):
                for _ in range(3):
                    ctx_tok = capture_enter_fn() if capture_enter_fn is not None else None
                    try:
                        raw_o = fn(*static_inputs)
                    finally:
                        if capture_exit_fn is not None:
                            capture_exit_fn(ctx_tok)
                    if isinstance(raw_o, torch.Tensor):
                        single_out = True
                        o_tup = (raw_o,)
                    else:
                        single_out = False
                        o_tup = tuple(raw_o)
                    if static_grad_outs is None:
                        static_grad_outs = tuple(torch.zeros_like(o) for o in o_tup)
                    _ = torch.autograd.grad(
                        o_tup,
                        grad_targets,
                        static_grad_outs,
                        retain_graph=False,
                        allow_unused=True,
                    )
            torch.cuda.current_stream(dev).wait_stream(side)
            torch.cuda.synchronize(dev)

            pool = torch.cuda.graphs.graph_pool_handle()
            g_fwd = torch.cuda.CUDAGraph()
            g_bwd = torch.cuda.CUDAGraph()

            ctx_tok = capture_enter_fn() if capture_enter_fn is not None else None
            try:
                with torch.cuda.graph(g_fwd, pool=pool):
                    raw_s = fn(*static_inputs)
            finally:
                cap_meta = capture_exit_fn(ctx_tok) if capture_exit_fn is not None else None

            s_outs = (raw_s,) if single_out else tuple(raw_s)

            with torch.cuda.graph(g_bwd, pool=pool):
                s_all_grads = torch.autograd.grad(
                    s_outs,
                    grad_targets,
                    static_grad_outs,
                    retain_graph=False,
                    allow_unused=True,
                )

            torch.cuda.synchronize(dev)

            n_req_in = len(req_in_indices)
            s_in_grads = tuple(s_all_grads[:n_req_in])
            s_param_grads = tuple(s_all_grads[n_req_in:])
            active_pairs = tuple(
                (p, sg.detach()) for p, sg in zip(params, s_param_grads) if sg is not None
            )
            first_grad_pair = None
            for idx_p, sg in enumerate(s_param_grads):
                if sg is not None:
                    first_grad_pair = (idx_p, sg.data_ptr())
                    break

            want_zc = os.environ.get("OPT_CG_ZEROCOPY_GRADS", "0") == "1"
            can_zc = (
                want_zc
                and not (dist.is_available() and dist.is_initialized())
                and not any(
                    getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None)
                    for p in params
                )
            )
            grad_anchor = torch.empty((0,), device=dev, dtype=torch.float32, requires_grad=True) if can_zc else None

            return _GraphEntry(
                g_fwd=g_fwd,
                g_bwd=g_bwd,
                pool=pool,
                static_inputs=static_inputs,
                req_in_indices=req_in_indices,
                static_outs=s_outs,
                static_grad_outs=static_grad_outs,
                grad_is_zero=[True] * len(static_grad_outs),
                static_in_grads=s_in_grads,
                static_param_grads=s_param_grads,
                params=params,
                active_param_grad_pairs=active_pairs,
                first_grad_pair=first_grad_pair,
                zerocopy_grads=can_zc,
                grad_anchor=grad_anchor,
                single_out=single_out,
                meta=cap_meta,
            )
        except Exception as _exc:
            if os.environ.get("OPT_CG_DEBUG", "0") == "1":
                import traceback
                print(f"[StaticModuleCUDAGraph] capture failed for key={key}: {_exc}")
                traceback.print_exc()
            return None
        finally:
            torch.cuda.set_rng_state(saved_cuda_rng, dev_idx)
            torch.set_rng_state(saved_cpu_rng)
