# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by Jinhui YE / HKUST University] in [2025].
"""
QwenPI_v3 Framework
A Qwen2.5-VL / Qwen3-VL + layer-wise cross-DiT flow-matching action head.

Released checkpoint
─────────────────────────────
- Qwen3-VL-4B + Bridge V2 + RT-1 (OXE) co-training, 69.8% avg success on
  SimplerEnv WidowX:
  https://huggingface.co/StarVLA/Qwen3VL-PI_v3-Bridge-RT_1

Key improvements over QwenPI
─────────────────────────────
1. **Compressed Action DiT via per-layer projectors**
   Each of the N VLM hidden-state layers is passed through a dedicated
   LayerNorm + Linear projector (`project_layers`) that maps the VLM hidden
   dimension (e.g. 2560) down to a smaller Action DiT latent dimension
   (e.g. 1024, controlled by `action_dit_hidden_dim`).  This reduces the
   action head parameter count by ~(vl_hidden / dit_hidden)² while keeping
   the full layer-wise cross-attention structure.

2. **Discretised-state language injection** (`add_discretized_state_to_instruction`)
   Proprioceptive state is quantised into 256 bins and appended to the
   language instruction as plain tokens (``[STATE] <bins> [ACTION]``),
   following the π₀.5 design.  This lets the VLM attend to state without
   any extra encoder module.

Together these two features bring QwenPI_v3 close to all the core
capabilities of π₀.5 within a single open-weight VLM framework.

Parameter breakdown (Qwen3-VL-4B + action_dit_hidden_dim=1024)
═══════════════════════════════════════════════════════════════
  Module                               Params        %
  ───────────────────────────────────────────────────
  qwen_vl_interface         4,437,815,808   87.5%
  action_model                538,678,305   10.6%
  project_layers               94,593,024    1.9%
  ───────────────────────────────────────────────────
  TOTAL                     5,071,087,137  100.0%
═══════════════════════════════════════════════════════════════
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


try:
    import triton
    import triton.language as tl

    _HAS_TRITON_PROJ = True
except Exception:
    _HAS_TRITON_PROJ = False

if _HAS_TRITON_PROJ:

    @triton.jit
    def _stack_fp32_to_bf16_kernel(ptrs_ptr, out_ptr, n_elems_per_t, BLOCK: tl.constexpr):
        t_idx = tl.program_id(1)
        blk_idx = tl.program_id(0)
        offs = blk_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems_per_t
        src_addr = tl.load(ptrs_ptr + t_idx)
        src_ptr = src_addr.to(tl.pointer_type(tl.float32))
        vals = tl.load(src_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + t_idx * n_elems_per_t + offs, vals.to(tl.bfloat16), mask=mask)


class _TritonStackCastFP32ToBF16Fn(torch.autograd.Function):
    """Fused pointer-array stack + FP32->BF16 cast eliminating the intermediate FP32 stacked weight buffer."""

    @staticmethod
    def forward(ctx, ptrs_gpu: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        n_layers = len(weights)
        w0 = weights[0]
        n_el = w0.numel()
        out = torch.empty((n_layers, *w0.shape), device=w0.device, dtype=torch.bfloat16)
        BLOCK = 2048
        grid = ((n_el + BLOCK - 1) // BLOCK, n_layers)
        _stack_fp32_to_bf16_kernel[grid](ptrs_gpu, out, n_el, BLOCK=BLOCK, num_warps=8)
        return out

    @staticmethod
    def backward(ctx, grad_out_bf16: torch.Tensor):
        # Single contiguous BF16->FP32 cast + zero-copy unbind views handed straight to AccumulateGrad
        return (None, *grad_out_bf16.to(torch.float32).unbind(0))


def _batched_project_layers_eager(
    x_all: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    lin_w: torch.Tensor,
    lin_b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dim = x_all.shape[-1]
    x_norm = F.layer_norm(x_all.float(), (dim,), eps=eps)
    x_norm = (x_norm * ln_w.unsqueeze(1) + ln_b.unsqueeze(1)).to(x_all.dtype)
    w_cast = lin_w.to(x_all.dtype)
    b_cast = lin_b.to(x_all.dtype)
    return torch.bmm(x_norm, w_cast.transpose(1, 2)) + b_cast.unsqueeze(1)


def _batched_project_layers_v2_eager(
    x_all: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    lin_w_bf16: torch.Tensor,
    lin_b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dim = x_all.shape[-1]
    x_norm = F.layer_norm(x_all.float(), (dim,), eps=eps)
    x_norm = (x_norm * ln_w.unsqueeze(1) + ln_b.unsqueeze(1)).to(x_all.dtype)
    w_cast = lin_w_bf16 if lin_w_bf16.dtype == x_all.dtype else lin_w_bf16.to(x_all.dtype)
    b_cast = lin_b.to(x_all.dtype)
    return torch.bmm(x_norm, w_cast.transpose(1, 2)) + b_cast.unsqueeze(1)


_COMPILED_BATCHED_PROJECTORS = None
_COMPILED_BATCHED_PROJECTORS_V2 = None


def _get_compiled_batched_projectors():
    global _COMPILED_BATCHED_PROJECTORS
    if _COMPILED_BATCHED_PROJECTORS is None:
        torch._dynamo.config.cache_size_limit = max(64, getattr(torch._dynamo.config, "cache_size_limit", 8))
        _COMPILED_BATCHED_PROJECTORS = torch.compile(_batched_project_layers_eager)
    return _COMPILED_BATCHED_PROJECTORS


def _get_compiled_batched_projectors_v2():
    global _COMPILED_BATCHED_PROJECTORS_V2
    if _COMPILED_BATCHED_PROJECTORS_V2 is None:
        torch._dynamo.config.cache_size_limit = max(64, getattr(torch._dynamo.config, "cache_size_limit", 8))
        _COMPILED_BATCHED_PROJECTORS_V2 = torch.compile(_batched_project_layers_v2_eager)
    return _COMPILED_BATCHED_PROJECTORS_V2

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config, populate_layerwise_dit_cfg
from starVLA.model.modules.action_model.LayerwiseFM_ActionHeader import LayerwiseFlowmatchingActionHead, get_action_model
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100
_STATE_BINS_256 = np.linspace(-1, 1, 256 + 1)[:-1]

####################################################
# ⚠️ Warning: This framework has been restructured and is NOT compatible with checkpoints created before 2025-10-20.
####################################################


# ──────────────────────────────────────────────────────────────────────
#  Default Config for QwenPI_v3
#  - Same shape as QwenPIDefaultConfig (see QwenPI.py) but introduces the
#    optional `action_dit_hidden_dim` knob inside diffusion_model_cfg.
#  - Setting action_dit_hidden_dim to a value smaller than the VLM hidden
#    size lets the Action DiT run at a "compressed" latent dim while
#    `Qwen_PI_v3.project_layers` does the LayerNorm+Linear compression of
#    each VL hidden state to that dim.
#  - Leaving it None (or omitting it from YAML) reproduces the QwenPI
#    behaviour: DiT hidden = VLM hidden, projection becomes nn.Identity().
# ──────────────────────────────────────────────────────────────────────
@dataclass
class QwenPI_v3DefaultConfig:
    """QwenPI_v3 framework default parameters.

    See ``starVLA/model/framework/VLM4A/diffusion_model_cfg.md`` for the
    relationship between vl_hidden_dim, action_dit_hidden_dim and
    cross_attention_dim.
    """

    name: str = "QwenPI_v3"

    # === VLM backbone (Qwen2.5-VL / Qwen3-VL) ===
    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct",
            "attn_implementation": "flash_attention_2",
            "vl_hidden_dim": 2048,  # auto-overridden at runtime from the loaded VLM
            "num_vl_layers": 36,  # auto-overridden at runtime from the loaded VLM
        }
    )

    # === Action head (Layer-wise Flow-matching / cross-DiT) ===
    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "LayerwiseFM",
            "action_dim": 7,
            "state_dim": 7,
            # Canonical chunk length (number of action steps the head predicts).
            # Legacy YAMLs may use future_action_window_size = action_horizon - 1;
            # apply_config_compat normalises both directions.
            "action_horizon": 16,
            "repeated_diffusion_steps": 2,
            "num_inference_timesteps": 4,
            "add_pos_embed": True,
            "max_seq_len": 1024,
            "num_target_vision_tokens": 32,
            "noise_beta_alpha": 1.5,
            "noise_beta_beta": 1.0,
            "noise_s": 0.999,
            "num_timestep_buckets": 1000,
            "diffusion_model_cfg": {
                # When set (e.g. 1024), DiT internal hidden = action_dit_hidden_dim
                # and Qwen_PI_v3.project_layers compress VL hidden to this dim.
                # When None, DiT internal hidden = vl_hidden_dim (== QwenPI behaviour).
                "action_dit_hidden_dim": 1024,
                "dropout": 0.2,
                "final_dropout": True,
                # A single mode switch: false is legacy all-cross, true is
                # canonical interleaved self/cross attention.
                # A checkpoint config containing this field overrides the
                # default; for old HF releases, use the matching code snapshot.
                "interleave_self_attention": False,
                # QwenPI_v3 intentionally keeps the historical layer-wise
                # all-cross-attention semantics by default, without changing
                # defaults for other frameworks.
                "norm_type": "ada_norm",
                "positional_embeddings": None,
                "attention_head_dim": 64,
            },
        }
    )


@FRAMEWORK_REGISTRY.register("QwenPI_v3")
class Qwen_PI_v3(baseframework):
    """
    Multimodal vision-language-action model (QwenPI_v3 variant).

    Architecture
    ────────────
    - Qwen2.5-VL / Qwen3-VL backbone for fused language / vision token embeddings.
    - Per-layer projectors (``project_layers``): one LayerNorm + Linear per VLM
      layer that compresses VLM hidden states from ``vl_hidden_dim`` down to
      ``action_dit_hidden_dim`` before feeding the Action DiT.
    - Layer-wise cross-DiT flow-matching action head that attends to every
      selected VLM layer in parallel.

    QwenPI_v3 defaults to the historical legacy all-cross-attention DiT
    forward. Set ``interleave_self_attention=true`` only for a checkpoint
    explicitly trained with the canonical interleaved forward. The historical
    ``use_canonical_forward`` boolean remains accepted as a compatibility alias
    for existing launchers and is mapped to the same single mode switch.

    Focus: predict a future action chunk conditioned on multi-view images
    and a natural-language instruction (with optional discretised state prefix).
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """

        super().__init__()
        # Merge framework defaults with YAML config (YAML wins on conflicts).
        self.config = merge_framework_config(QwenPI_v3DefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        # Read the actual hidden size and layer count from the loaded VLM.
        # `output_hidden_states=True` returns (num_hidden_layers + 1) tensors
        # (embedding output + every layer's output), and we keep the last
        # `num_hidden_layers` of them for layer-wise cross-attn — so the DiT
        # depth and project_layers count must match `num_hidden_layers` exactly.
        # Qwen3-VL stores num_hidden_layers under text_config; Qwen2.5-VL puts it
        # on the top-level config.  getattr(..., vlm_hf_cfg) handles both cases.
        vlm_hf_cfg = self.qwen_vl_interface.model.config
        text_cfg = getattr(vlm_hf_cfg, "text_config", vlm_hf_cfg)
        num_vl_layers = int(text_cfg.num_hidden_layers)
        llm_hidden_size = int(vlm_hf_cfg.hidden_size)
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers

        # Resolve the Action DiT hidden dim BEFORE building the action head,
        # so that LayerwiseFlowmatchingActionHead constructs DiT at the right size.
        # If the user did not specify it, fall back to the LLM hidden size
        # (i.e. behave like QwenPI: project_layers becomes nn.Identity()).
        #
        # NOTE: `action_dit_hidden_dim` is a framework-side hint only — it is
        # NOT a DiT constructor kwarg, so we keep it out of diffusion_model_cfg
        # and instead pass it through `populate_layerwise_dit_cfg`, which writes
        # the canonical DiT-shape fields (input_embedding_dim, cross_attention_dim,
        # num_attention_heads).
        diffusion_model_cfg = self.config.framework.action_model.diffusion_model_cfg
        action_dit_hidden_dim = diffusion_model_cfg.get("action_dit_hidden_dim", None)
        if action_dit_hidden_dim is None:
            action_dit_hidden_dim = llm_hidden_size
        self.action_dit_hidden_dim = int(action_dit_hidden_dim)

        # Push the resolved DiT shape into diffusion_model_cfg.  The action head
        # is intentionally agnostic of qwenvl.* — it only consumes this dict.
        populate_layerwise_dit_cfg(
            self.config,
            dit_hidden_dim=self.action_dit_hidden_dim,
            num_dit_layers=num_vl_layers,
        )

        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(config=self.config)
        self.num_action_dit_layers = len(self.action_model.model.transformer_blocks)

        # Layer-wise projector: map each selected VL hidden to Action DiT hidden space.
        # This explicitly decouples VL representation size from action DiT latent size.
        self.project_layers = nn.ModuleList(
            [
                (
                    nn.Identity()
                    if llm_hidden_size == self.action_dit_hidden_dim
                    else nn.Sequential(
                        nn.LayerNorm(llm_hidden_size),
                        nn.Linear(llm_hidden_size, self.action_dit_hidden_dim),
                    )
                )
                for _ in range(self.num_action_dit_layers)
            ]
        )

        # `action_horizon` is the single source of truth for chunk length.
        # Legacy aliases (`future_action_window_size`, `past_action_window_size`)
        # are normalised upstream by `share_tools.apply_config_compat`, so we
        # only ever read `action_horizon` here.
        self.action_horizon = int(self.config.framework.action_model.action_horizon)
        self._opt_fast_projectors = (
            os.environ.get("OPT_FAST_PROJECTORS", "0") == "1"
            and llm_hidden_size != self.action_dit_hidden_dim
            and len(self.project_layers) > 1
        )
        self._opt_fast_projectors_v2 = (
            os.environ.get("OPT_FAST_PROJECTORS_V2", "0") == "1"
            and llm_hidden_size != self.action_dit_hidden_dim
            and len(self.project_layers) > 1
        )
        if self._opt_fast_projectors_v2 and hasattr(self.qwen_vl_interface, "_want_stacked_hs"):
            self.qwen_vl_interface._want_stacked_hs = True
        self._lin_w_ptrs_cache = None
        self._staged_instructions = None
        self._opt_fast_qwen_inputs = os.environ.get("OPT_FAST_QWEN_INPUTS", "0") == "1"
        self._act_pin_bufs = None
        self._act_pin_slot = 0

    def prepare_batch_cpu(self, examples: List[dict]) -> None:
        """Pure-CPU background prefetch staging for images, discretized state, and tokenization."""
        if not examples or not hasattr(self.qwen_vl_interface, "stage_qwenvl_cpu_inputs"):
            return
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        if state is not None:
            instructions = self.add_discretized_state_to_instruction(instructions, state)
        if self.qwen_vl_interface.stage_qwenvl_cpu_inputs(batch_images, instructions):
            self._staged_instructions = (id(examples), instructions)

    def _project_vl_hidden_for_action(self, vl_embs_list):
        """Project layer-wise VL hidden states to the hidden space expected by Action DiT."""
        is_stacked = isinstance(vl_embs_list, torch.Tensor) and vl_embs_list.ndim == 4
        n_layers = vl_embs_list.shape[0] if is_stacked else len(vl_embs_list)
        if n_layers != len(self.project_layers):
            raise ValueError(
                f"Layer number mismatch: got {n_layers} VL layers, "
                f"but project_layers has {len(self.project_layers)} layers."
            )
        ref_t = vl_embs_list if is_stacked else vl_embs_list[0]
        if self._opt_fast_projectors_v2 and ref_t.device.type == "cuda":
            if is_stacked:
                _, bsz, seq_len, dim = vl_embs_list.shape
                x_all = vl_embs_list.reshape(n_layers, bsz * seq_len, dim)
            else:
                bsz, seq_len, dim = vl_embs_list[0].shape
                x_all = torch.stack(vl_embs_list, dim=0).reshape(n_layers, bsz * seq_len, dim)
            ln_w = torch.stack([p[0].weight for p in self.project_layers], dim=0)
            ln_b = torch.stack([p[0].bias for p in self.project_layers], dim=0)
            lin_b = torch.stack([p[1].bias for p in self.project_layers], dim=0)
            eps = float(self.project_layers[0][0].eps)
            lin_ws = [p[1].weight for p in self.project_layers]
            if (
                _HAS_TRITON_PROJ
                and x_all.dtype == torch.bfloat16
                and lin_ws[0].dtype == torch.float32
                and all(w.is_contiguous() for w in lin_ws)
            ):
                ptr_key = (ref_t.device, tuple(w.data_ptr() for w in lin_ws))
                if self._lin_w_ptrs_cache is None or self._lin_w_ptrs_cache[0] != ptr_key:
                    ptrs_gpu = torch.tensor(ptr_key[1], device=ref_t.device, dtype=torch.int64)
                    self._lin_w_ptrs_cache = (ptr_key, ptrs_gpu)
                lin_w_bf16 = _TritonStackCastFP32ToBF16Fn.apply(self._lin_w_ptrs_cache[1], *lin_ws)
                out = _get_compiled_batched_projectors_v2()(x_all, ln_w, ln_b, lin_w_bf16, lin_b, eps)
            else:
                lin_w = torch.stack(lin_ws, dim=0)
                out = _get_compiled_batched_projectors()(x_all, ln_w, ln_b, lin_w, lin_b, eps)
            # Return contiguous 4D (L, B, S, D) directly so DiT CUDAGraph performs 1 copy instead of 36.
            return out.view(n_layers, bsz, seq_len, -1)
        if self._opt_fast_projectors and ref_t.device.type == "cuda":
            if is_stacked:
                _, bsz, seq_len, dim = vl_embs_list.shape
                x_all = vl_embs_list.reshape(n_layers, bsz * seq_len, dim)
            else:
                bsz, seq_len, dim = vl_embs_list[0].shape
                x_all = torch.stack(vl_embs_list, dim=0).reshape(n_layers, bsz * seq_len, dim)
            ln_w = torch.stack([p[0].weight for p in self.project_layers], dim=0)
            ln_b = torch.stack([p[0].bias for p in self.project_layers], dim=0)
            lin_w = torch.stack([p[1].weight for p in self.project_layers], dim=0)
            lin_b = torch.stack([p[1].bias for p in self.project_layers], dim=0)
            eps = float(self.project_layers[0][0].eps)
            out = _get_compiled_batched_projectors()(x_all, ln_w, ln_b, lin_w, lin_b, eps)
            return list(out.view(n_layers, bsz, seq_len, -1).unbind(0))
        if is_stacked:
            vl_embs_list = list(vl_embs_list.unbind(0))
        return [proj(vl_h) for proj, vl_h in zip(self.project_layers, vl_embs_list)]

    def _encode_vl_hidden_states(
        self, batch_images: List, instructions: List[str]
    ) -> tuple:
        """Run QwenVL, project hidden states, and return (layer-wise embeddings, attention_mask) for the Action DiT."""
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions
        )
        attention_mask = qwen_inputs.get("attention_mask", None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            stacked_hs = getattr(qwenvl_outputs, "_starvla_stacked_hs", None)
            if (
                self._opt_fast_projectors_v2
                and stacked_hs is not None
                and stacked_hs.shape[0] == self.num_action_dit_layers
            ):
                vl_embs_list = self._project_vl_hidden_for_action(stacked_hs)
            else:
                vl_embs_list = list(qwenvl_outputs.hidden_states[-self.num_action_dit_layers:])
                vl_embs_list = self._project_vl_hidden_for_action(vl_embs_list)
        return vl_embs_list, attention_mask

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        Args:
            examples: List[dict], each dict requires:
                - image: List[PIL.Image] (multi-view)
                - lang: str instruction
                - action: np.ndarray or list shaped [T, action_dim]
        Returns:
            dict:
                action_loss (torch.Tensor): Scalar diffusion noise prediction loss.
        """
        batch_images = [example["image"] for example in examples]  # List[List[PIL.Image]], length B
        actions = [example["action"] for example in examples]  # List[ndarray (T, action_dim)]

        staged = self._staged_instructions
        if staged is not None and staged[0] == id(examples):
            self._staged_instructions = None
            instructions = staged[1]
        else:
            instructions = [example["lang"] for example in examples]  # List[str], length B
            state = (
                [example["state"] for example in examples] if "state" in examples[0] else None
            )  # List[ndarray (1, state_dim)] or None
            # Prepend discretised proprioceptive state to each instruction string.
            instructions = (
                self.add_discretized_state_to_instruction(instructions, state) if state is not None else instructions
            )
        state = None  # state is now encoded in the instruction tokens

        # Step 1: encode through QwenVL
        vl_embs_list, backbone_attention_mask = self._encode_vl_hidden_states(batch_images, instructions)
        base_hidden = vl_embs_list[-1]

        # Step 2: compute flow-matching loss over the action chunk
        with torch.autocast("cuda", dtype=torch.float32):
            # Align labels: keep only the last action_horizon timesteps.
            if self._opt_fast_qwen_inputs and base_hidden.device.type == "cuda":
                arr = np.asarray(actions)
                t_cpu = torch.from_numpy(arr)
                if (
                    self._act_pin_bufs is None
                    or self._act_pin_bufs[0].shape != t_cpu.shape
                    or self._act_pin_bufs[0].dtype != t_cpu.dtype
                ):
                    self._act_pin_bufs = (
                        torch.empty(t_cpu.shape, dtype=t_cpu.dtype, pin_memory=True),
                        torch.empty(t_cpu.shape, dtype=t_cpu.dtype, pin_memory=True),
                    )
                pin = self._act_pin_bufs[self._act_pin_slot]
                self._act_pin_slot ^= 1
                pin.copy_(t_cpu)
                actions = pin.to(device=base_hidden.device, non_blocking=True).to(dtype=base_hidden.dtype)
            else:
                actions = torch.from_numpy(np.asarray(actions)).to(
                    device=base_hidden.device, dtype=base_hidden.dtype, non_blocking=True
                )  # [B, T_full, action_dim]
            actions_target = actions[:, -self.action_horizon :, :]  # (B, action_horizon, action_dim)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 16) if self.config and self.config.trainer else 4
            )
            
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            if os.environ.get("OPT_DIT_DEDUP_KV", "0") == "1":
                # DedupCrossAttnProcessor2_0 handles unrepeated K/V of shape (B, S_vl, D) directly.
                vl_embs_list_repeated = vl_embs_list
                if backbone_attention_mask is not None:
                    backbone_attention_mask = backbone_attention_mask.to(dtype=torch.bool)
            else:
                # Repeat every VLM layer embedding to match the duplicated action batch.
                if isinstance(vl_embs_list, torch.Tensor) and vl_embs_list.ndim == 4:
                    vl_embs_list_repeated = vl_embs_list.repeat(1, repeated_diffusion_steps, 1, 1)
                else:
                    vl_embs_list_repeated = [h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list]
                if backbone_attention_mask is not None:
                    backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                        dtype=torch.bool
                    )

            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=base_hidden.device, dtype=base_hidden.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(
                vl_embs_list_repeated,
                actions_target_repeated,
                state_repeated,
                encoder_attention_mask=backbone_attention_mask,
            )

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """
        Run inference and return a denoised action trajectory.

        Steps:
          1. Optionally resize images to the training observation resolution.
          2. Encode images + instruction (with discretised state prefix) through QwenVL.
          3. Project layer-wise VLM hidden states to the Action DiT latent space.
          4. Run the flow-matching sampler to produce the action chunk.

        Args:
            examples: List[dict], each entry requires:
                - image: List[PIL.Image] (multi-view)
                - lang:  str instruction
                - state: np.ndarray shaped (1, state_dim), optional

        Returns:
            dict:
                normalized_actions (np.ndarray): Shape (B, action_horizon, action_dim),
                    denoised actions in the normalised action space.
        """

        batch_images = [to_pil_preserve(example["image"]) for example in examples]  # List[List[PIL.Image]]
        instructions = [example["lang"] for example in examples]  # List[str]
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # List[ndarray] or None

        # Encode proprioceptive state into the instruction string, then discard raw state.
        instructions = (
            self.add_discretized_state_to_instruction(instructions, state) if state is not None else instructions
        )
        state = None

        # Optionally resize images to the resolution used during training.
        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        # Step 1: encode through QwenVL
        vl_embs_list, backbone_attention_mask = self._encode_vl_hidden_states(batch_images, instructions)
        base_hidden = vl_embs_list[-1]
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(dtype=torch.bool)

        state = (
            torch.from_numpy(np.array(state)).to(base_hidden.device, dtype=base_hidden.dtype)
            if state is not None
            else None
        )
        # Step 2: run the flow-matching sampler to produce the denoised action chunk.
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                vl_embs_list, state, encoder_attention_mask=backbone_attention_mask
            )  # (B, action_horizon, action_dim)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}

    def state2str_transform(self, state: np.ndarray) -> str:
        """Quantise a state vector into 256 uniform bins and return it as a space-separated token string.

        Follows the π₀.5 convention: bins span [-1, 1] uniformly.
        Example: [-0.5, 0.1, 0.8] -> "95 133 203"
        """
        discretized_state = np.digitize(state, bins=_STATE_BINS_256) - 1
        return " ".join(map(str, discretized_state))

    def add_discretized_state_to_instruction(self, instructions: List[str], states: List[np.ndarray]) -> List[str]:
        """Append discretised proprioceptive state tokens to each instruction.

        Format: ``<original instruction> [STATE] <bin indices> [ACTION]``
        This lets the VLM attend to the robot state purely through its
        existing text-token pathway — no extra encoder required.
        """
        updated_instructions = []
        for instr, state in zip(instructions, states):
            state_str = self.state2str_transform(state[0])
            updated_instructions.append(f"{instr} [STATE] {state_str} [ACTION]")
        return updated_instructions


if __name__ == "__main__":
    import argparse

    import debugpy
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()
    import os

    if os.getenv("DEBUG_MODE", "0") == "1":
        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()
    args.config_yaml = "examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"

    model = Qwen_PI_v3(cfg)
    # ckpt="/mnt/petrelfs/yejinhui/Projects/llavavla/results/Checkpoints/1011_qwenpi/checkpoints/need_steps_10000_pytorch_model.pt"
    # model = Qwen_PI.from_pretrained(ckpt)
    print(model)

    def print_model_size(m: nn.Module, depth: int = 1):
        """Print parameter counts for each top-level submodule (depth=1)."""
        total = sum(p.numel() for p in m.parameters())
        print(f"\n{'='*55}")
        print(f"{'Module':<35} {'Params':>12}  {'%':>6}")
        print(f"{'-'*55}")
        for name, child in m.named_children():
            n = sum(p.numel() for p in child.parameters())
            print(f"  {name:<33} {n:>12,}  {100*n/total:>5.1f}%")
        print(f"{'-'*55}")
        print(f"  {'TOTAL':<33} {total:>12,}  100.0%")
        print(f"{'='*55}\n")

    print_model_size(model, depth=1)

    # fake sample
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16),  # action_chunk, action_dim
        "image": [image, image],  # two views
        "lang": "This is a fake instruction for testing.",
        "state": np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16),  # chunk, state_dim
    }

    batch = [sample, sample]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output["action_loss"]
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action([sample])
    normalized_actions = predict_output["normalized_actions"]
    print(f"Unnormalized Action: {normalized_actions}")

    # # # Advance: try forward model with dataloader
    # # # can be fake sample, but here get from dataloader for simpler
    # from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    # vla_dataset_cfg = cfg.datasets.vla_data
    # vla_dataset_cfg.include_state = True

    # dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    # from torch.utils.data import DataLoader

    # train_dataloader = DataLoader(
    #     dataset,
    #     batch_size=2,
    #     num_workers=1,  # For Debug
    #     collate_fn=collate_fn,
    # )
    # #
    # for batch in tqdm(train_dataloader, desc="Processing Batches"):
    #     batch
    #     break

    # # try get model
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)
    # model(batch)

    # action = model.predict_action(batch)
