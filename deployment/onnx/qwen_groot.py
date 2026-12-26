# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Two-stage ONNX export and runtime wrapper for ``QwenGR00T``.

Inference in ``Qwen_GR00T.predict_action`` splits cleanly into two graphs while
keeping tokenizer / image patchify / 3D mRoPE index preprocessing on the host
(Python) side:

1. ``vlm_encoder.onnx`` (:class:`QwenGR00TVLMEncoderWrapper`)
   - Wraps the inner Qwen-VL multimodal backbone (``Qwen3VLModel`` / ``Qwen2_5_VLModel``)
     and skips ``lm_head`` (plus auto-detects whether ``hidden_states[-1]`` is pre-norm
     or post-norm to stay bit-faithful to ``Qwen_GR00T.predict_action``).
   - Inputs: ``input_ids`` ``[B, L]``, ``attention_mask`` ``[B, L]``,
     ``position_ids`` ``[3, B, L]``, ``pixel_values`` ``[N_patches, C_patch]``,
     ``image_grid_thw`` ``[N_imgs, 3]``
   - Output: ``vl_embs`` ``[B, L, H]``

2. ``action_head.onnx`` (:class:`QwenGR00TActionHeadStepWrapper`)
   - Single Euler denoising step of :class:`FlowmatchingActionHead`
   - Inputs: ``vl_embs`` ``[B, L, H]``, ``encoder_attention_mask`` ``[B, L]``,
     ``noisy_actions`` ``[B, T, action_dim]``, ``timestep`` ``[B]``
     (and ``state`` ``[B, S, state_dim]`` when ``use_state=True``)
   - Output: ``pred_velocity`` ``[B, T, action_dim]``

Keeping the Euler integration loop outside ``action_head.onnx`` keeps the graph
free of dynamic control flow and allows changing ``num_inference_timesteps`` at
runtime without re-exporting.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.training.trainer_utils.trainer_tools import resize_images

EXPORT_FORMAT_VERSION = 1
META_FILENAME = "export_meta.json"
VLM_ONNX_FILENAME = "vlm_encoder.onnx"
ACTION_HEAD_ONNX_FILENAME = "action_head.onnx"

_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def _resolve_torch_dtype(dtype: str | torch.dtype) -> Tuple[torch.dtype, str]:
    if isinstance(dtype, torch.dtype):
        for name, val in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
            if dtype == val:
                return val, name
        raise ValueError(f"Unsupported export dtype: {dtype}")
    key = str(dtype).lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported export dtype `{dtype}`. Expected one of fp32, fp16, bf16.")
    resolved = _DTYPE_MAP[key]
    canonical = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[resolved]
    return resolved, canonical


def _torch_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    t = tensor.detach().cpu()
    if t.dtype == torch.bfloat16:
        return t.to(torch.float32).numpy()
    return t.numpy()


def _get_vlm_backbone(vlm_model: nn.Module) -> nn.Module:
    """Return the inner multimodal backbone (skipping ``lm_head`` when present)."""
    inner = getattr(vlm_model, "model", None)
    if inner is not None and isinstance(inner, nn.Module):
        return inner
    return vlm_model


def make_4d_causal_attention_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build a pure-tensor 4D additive causal + padding mask ``[B, 1, L, L]``.

    Passing an already prepared 4D mask hits the early-exit path in
    ``transformers.masking_utils.create_causal_mask``, avoiding its
    ``torch.vmap`` implementation which cannot be traced by ``torch.onnx.export``.
    Uses pure ``arange`` comparisons (avoiding ``EyeLike``/``Trilu``) for full
    ONNX Runtime and TensorRT compatibility.
    """
    bsz, seq_len = attention_mask_2d.shape
    device = attention_mask_2d.device
    min_val = torch.finfo(dtype).min
    pos = torch.arange(seq_len, device=device)
    causal = pos.unsqueeze(0) > pos.unsqueeze(1)  # [L, L], k > q
    diag = pos.unsqueeze(0) == pos.unsqueeze(1)  # [L, L], k == q
    pad_mask = (attention_mask_2d == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
    combined = (causal.unsqueeze(0).unsqueeze(0) | pad_mask) & (~diag.unsqueeze(0).unsqueeze(0))
    return torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=device).masked_fill(combined, min_val)


def _onnx_safe_deepstack_process(
    hidden_states: torch.Tensor,
    visual_pos_masks: torch.Tensor,
    visual_embeds: torch.Tensor,
) -> torch.Tensor:
    """ONNX-exportable equivalent of ``Qwen3VLTextModel._deepstack_process``.

    Replaces boolean fancy-index in-place addition
    (``hidden_states[visual_pos_masks, :] += visual_embeds``), which causes
    TorchScript ONNX export to emit an invalid broadcast ``Add``, with
    mathematically identical ``zeros.masked_scatter(...) + hidden_states``.
    """
    mask = visual_pos_masks.to(hidden_states.device).unsqueeze(-1).expand_as(hidden_states)
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    delta = torch.zeros_like(hidden_states).masked_scatter(mask, visual_embeds)
    return hidden_states + delta


def compute_qwen_vl_mrope_position_ids(
    input_ids: np.ndarray,
    attention_mask: Optional[np.ndarray],
    image_grid_thw: Optional[np.ndarray],
    *,
    spatial_merge_size: int,
    image_token_id: int,
    vision_start_token_id: int,
) -> np.ndarray:
    """Compute 3D mRoPE ``position_ids`` ``[3, B, L]`` in pure NumPy.

    Matches ``Qwen3VLModel.get_rope_index`` and ``Qwen2_5_VLModel.get_rope_index``
    for image+text inputs without requiring PyTorch model weights at deployment time.
    """
    input_ids = np.asarray(input_ids, dtype=np.int64)
    batch_size, seq_len = input_ids.shape
    if attention_mask is None:
        attn = np.ones((batch_size, seq_len), dtype=np.int64)
    else:
        attn = np.asarray(attention_mask, dtype=np.int64)

    if image_grid_thw is None:
        pos = np.cumsum(attn, axis=-1) - 1
        pos = np.where(attn == 0, 1, pos)
        return np.broadcast_to(pos[None, :, :], (3, batch_size, seq_len)).copy()

    grid_thw = np.asarray(image_grid_thw, dtype=np.int64)
    position_ids = np.ones((3, batch_size, seq_len), dtype=np.int64)
    image_index = 0

    for b in range(batch_size):
        valid_mask = attn[b] == 1
        valid_ids = input_ids[b][valid_mask]
        input_tokens = valid_ids.tolist()

        vision_starts = np.nonzero(valid_ids == vision_start_token_id)[0]
        image_nums = 0
        for idx in vision_starts:
            if idx + 1 < len(valid_ids) and valid_ids[idx + 1] == image_token_id:
                image_nums += 1

        llm_pos_ids_list: List[np.ndarray] = []
        st = 0
        for _ in range(image_nums):
            ed = input_tokens.index(image_token_id, st)
            t_val, h_val, w_val = (
                int(grid_thw[image_index, 0]),
                int(grid_thw[image_index, 1]) // spatial_merge_size,
                int(grid_thw[image_index, 2]) // spatial_merge_size,
            )
            image_index += 1

            text_len = ed - st
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            if text_len > 0:
                text_pos = np.arange(text_len, dtype=np.int64)[None, :] + st_idx
                llm_pos_ids_list.append(np.repeat(text_pos, 3, axis=0))

            t_index = np.broadcast_to(np.arange(t_val, dtype=np.int64)[:, None], (t_val, h_val * w_val)).reshape(-1)
            h_index = np.broadcast_to(np.arange(h_val, dtype=np.int64)[None, :, None], (t_val, h_val, w_val)).reshape(-1)
            w_index = np.broadcast_to(np.arange(w_val, dtype=np.int64)[None, None, :], (t_val, h_val, w_val)).reshape(-1)
            vis_pos = np.stack([t_index, h_index, w_index], axis=0) + text_len + st_idx
            llm_pos_ids_list.append(vis_pos)
            st = ed + t_val * h_val * w_val

        if st < len(input_tokens):
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            text_len = len(input_tokens) - st
            text_pos = np.arange(text_len, dtype=np.int64)[None, :] + st_idx
            llm_pos_ids_list.append(np.repeat(text_pos, 3, axis=0))

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1)
        position_ids[:, b, valid_mask] = llm_positions

    return position_ids


def _extract_mrope_config(vlm_model: nn.Module) -> Optional[Dict[str, int]]:
    cfg = getattr(vlm_model, "config", None)
    vision_cfg = getattr(cfg, "vision_config", None)
    if cfg is None or vision_cfg is None:
        return None
    if not all(hasattr(cfg, k) for k in ("image_token_id", "vision_start_token_id")):
        return None
    if not hasattr(vision_cfg, "spatial_merge_size"):
        return None
    return {
        "spatial_merge_size": int(vision_cfg.spatial_merge_size),
        "image_token_id": int(cfg.image_token_id),
        "vision_start_token_id": int(cfg.vision_start_token_id),
    }


def _detect_skip_final_norm(
    vlm_model: nn.Module,
    sample_inputs: Dict[str, torch.Tensor],
) -> bool:
    """Detect whether ``vlm_model(..., output_hidden_states=True).hidden_states[-1]``
    is pre-``language_model.norm`` (e.g. ``Qwen3VLForConditionalGeneration`` in
    ``transformers==4.57``) or post-norm (e.g. ``Qwen2_5_VLForConditionalGeneration``).
    """
    inner = _get_vlm_backbone(vlm_model)
    lm = getattr(inner, "language_model", None)
    if inner is vlm_model or lm is None or not hasattr(lm, "norm"):
        return False

    call_kwargs = {
        k: v for k, v in sample_inputs.items() if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
    }
    with torch.no_grad():
        full_hs = vlm_model(
            **call_kwargs,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-1]
        inner_last = inner(
            **call_kwargs,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state

        diff_direct = float((full_hs - inner_last).abs().max().item())
        if diff_direct <= 1e-4:
            return False
        diff_normed = float((lm.norm(full_hs) - inner_last).abs().max().item())
        return diff_normed < diff_direct * 0.05


class _OnnxSafeDiffusersAttnProcessor:
    """Eager MatMul+Softmax+MatMul Diffusers attention processor with bool-mask support.

    Diffusers' built-in ``AttnProcessor2_0`` uses ``F.scaled_dot_product_attention``
    while legacy ``AttnProcessor`` calls ``torch.baddbmm`` (which rejects bool
    ``encoder_attention_mask``). This processor handles both bool (True=keep)
    and additive float masks cleanly for ONNX Runtime and TensorRT.
    """

    def __call__(
        self,
        attn: Any,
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
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, seq_len, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        kv_len = key.shape[1]

        query = query.view(batch_size, seq_len, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, kv_len, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, kv_len, attn.heads, head_dim).transpose(1, 2)

        if getattr(attn, "norm_q", None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, "norm_k", None) is not None:
            key = attn.norm_k(key)

        scale = head_dim**-0.5
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, K]
            elif attention_mask.ndim == 3:
                mask = attention_mask.unsqueeze(1)
            else:
                mask = attention_mask
            if mask.dtype == torch.bool:
                min_val = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(~mask, min_val)
            else:
                scores = scores + mask.to(dtype=scores.dtype)

        probs = torch.softmax(scores, dim=-1)
        hidden_states = torch.matmul(probs, value)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, seq_len, inner_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


@contextlib.contextmanager
def _export_safe_attention(framework: nn.Module, vlm_attn: str = "eager", dit_eager: bool = True):
    """Temporarily switch VLM and DiT attention implementations for ONNX tracing."""
    saved_vlm_configs: list[tuple[Any, str, Any]] = []
    vlm_model = getattr(getattr(framework, "qwen_vl_interface", None), "model", None)
    if vlm_model is not None and vlm_attn:
        seen_ids: set[int] = set()
        for candidate in (
            getattr(vlm_model, "config", None),
            getattr(getattr(vlm_model, "config", None), "text_config", None),
            getattr(getattr(vlm_model, "config", None), "vision_config", None),
            getattr(getattr(vlm_model, "model", None), "config", None),
            getattr(getattr(getattr(vlm_model, "model", None), "language_model", None), "config", None),
            getattr(getattr(vlm_model, "visual", None), "config", None),
            getattr(getattr(getattr(vlm_model, "model", None), "visual", None), "config", None),
        ):
            if candidate is not None and id(candidate) not in seen_ids and hasattr(candidate, "_attn_implementation"):
                seen_ids.add(id(candidate))
                saved_vlm_configs.append((candidate, "_attn_implementation", candidate._attn_implementation))
                candidate._attn_implementation = vlm_attn

    saved_dit_processors: list[tuple[nn.Module, Any]] = []
    if dit_eager and hasattr(framework, "action_model"):
        safe_proc = _OnnxSafeDiffusersAttnProcessor()
        for module in framework.action_model.modules():
            if hasattr(module, "processor") and hasattr(module, "set_processor"):
                saved_dit_processors.append((module, module.processor))
                module.set_processor(safe_proc)

    try:
        yield
    finally:
        for cfg_obj, attr, old_val in reversed(saved_vlm_configs):
            setattr(cfg_obj, attr, old_val)
        for module, old_proc in reversed(saved_dit_processors):
            module.set_processor(old_proc)


class QwenGR00TVLMEncoderWrapper(nn.Module):
    """Export wrapper for the Qwen-VL encoder stage of ``QwenGR00T``.

    Skips ``lm_head`` and returns the exact tensor that ``Qwen_GR00T.predict_action``
    reads from ``qwenvl_outputs.hidden_states[-1]`` while bypassing ``torch.vmap``
    causal mask creation and Qwen3-VL's boolean-index DeepStack mutation.
    """

    def __init__(
        self,
        vlm_model: nn.Module,
        *,
        include_vision_inputs: bool = True,
        include_position_ids: bool = True,
        skip_final_norm: bool = False,
        use_4d_causal_mask: bool = True,
        fixed_image_grid_thw: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.backbone = _get_vlm_backbone(vlm_model)
        self.uses_inner_backbone = self.backbone is not vlm_model
        self.include_vision_inputs = include_vision_inputs
        self.include_position_ids = include_position_ids
        self.skip_final_norm = skip_final_norm
        self.use_4d_causal_mask = use_4d_causal_mask
        if fixed_image_grid_thw is not None:
            self.register_buffer(
                "_fixed_image_grid_thw",
                fixed_image_grid_thw.detach().clone().to(dtype=torch.long),
                persistent=False,
            )
        else:
            self._fixed_image_grid_thw = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = next(self.backbone.parameters()).dtype
        attn_for_model = (
            make_4d_causal_attention_mask(attention_mask, dtype) if self.use_4d_causal_mask else attention_mask
        )

        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_for_model,
            "use_cache": False,
            "output_attentions": False,
            "return_dict": True,
        }
        if self.include_position_ids and position_ids is not None:
            kwargs["position_ids"] = position_ids
        if self.include_vision_inputs and pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
        effective_grid = image_grid_thw if image_grid_thw is not None else self._fixed_image_grid_thw
        if self.include_vision_inputs and effective_grid is not None:
            kwargs["image_grid_thw"] = effective_grid

        lm = getattr(self.backbone, "language_model", None)
        orig_norm = getattr(lm, "norm", None) if (lm is not None and self.skip_final_norm) else None
        orig_deepstack = getattr(lm, "_deepstack_process", None) if lm is not None else None

        try:
            if orig_norm is not None:
                lm.norm = nn.Identity()
            if orig_deepstack is not None:
                lm._deepstack_process = _onnx_safe_deepstack_process

            if self.uses_inner_backbone:
                kwargs["output_hidden_states"] = False
                outputs = self.backbone(**kwargs)
                return outputs.last_hidden_state

            kwargs["output_hidden_states"] = True
            outputs = self.backbone(**kwargs)
            if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
                return outputs.last_hidden_state
            return outputs.hidden_states[-1]
        finally:
            if orig_norm is not None:
                lm.norm = orig_norm
            if orig_deepstack is not None:
                lm._deepstack_process = orig_deepstack


class QwenGR00TActionHeadStepWrapper(nn.Module):
    """Single Euler denoising step wrapper for ``FlowmatchingActionHead``.

    Matches the body of ``FlowmatchingActionHead.predict_action`` verbatim so
    that running the Euler loop externally yields numerically identical actions
    while keeping ``num_inference_timesteps`` configurable at runtime.
    """

    def __init__(self, action_head: nn.Module, use_state: bool = False) -> None:
        super().__init__()
        self.action_head = action_head
        if use_state and getattr(action_head, "state_encoder", None) is None:
            raise ValueError("use_state=True requested, but action_head.state_encoder is None.")
        self.use_state = bool(use_state)
        self.action_horizon = int(action_head.action_horizon)
        self.register_buffer(
            "_pos_ids",
            torch.arange(self.action_horizon, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        vl_embs: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        action_features = self.action_head.action_encoder(noisy_actions, timestep)
        if self.action_head.config.add_pos_embed:
            pos_embs = self.action_head.position_embedding(self._pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        future_tokens = self.action_head.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        if self.use_state:
            if state is None:
                raise ValueError("Action head exported with use_state=True requires `state` tensor.")
            state_features = self.action_head.state_encoder(state)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        else:
            sa_embs = torch.cat((future_tokens, action_features), dim=1)

        model_output = self.action_head.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=timestep,
        )
        pred = self.action_head.action_decoder(model_output)
        return pred[:, -self.action_horizon :]


@dataclass
class ExportResult:
    output_dir: str
    vlm_onnx_path: str
    action_head_onnx_path: str
    meta_path: str
    metadata: Dict[str, Any]


@dataclass
class VerificationReport:
    vlm_max_abs_diff: float
    vlm_mean_abs_diff: float
    action_step_max_abs_diff: float
    action_step_mean_abs_diff: float
    e2e_max_abs_diff: float
    e2e_mean_abs_diff: float
    e2e_cosine_sim: float
    num_inference_timesteps: int
    providers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _export_onnx_module(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Dict[str, Dict[int, str]] | None,
    opset_version: int,
    use_external_data: bool = False,
) -> None:
    """Export ``module`` with clean single-file external-data handling for >2GB models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_path = output_path.with_name(output_path.name + ".data")
    if data_path.exists():
        data_path.unlink()

    export_kwargs: Dict[str, Any] = {
        "input_names": list(input_names),
        "output_names": list(output_names),
        "dynamic_axes": dynamic_axes,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
    }
    try:
        import inspect

        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
    except Exception:
        pass

    torch.onnx.export(module, args, str(output_path), **export_kwargs)

    if use_external_data:
        import onnx

        # Inspect external file locations BEFORE loading tensors into memory
        # (loading external data clears data_location in the in-memory proto).
        meta_proto = onnx.load(str(output_path), load_external_data=False)
        existing_external_files: set[Path] = set()
        for init in meta_proto.graph.initializer:
            if init.data_location == onnx.TensorProto.EXTERNAL:
                for entry in init.external_data:
                    if entry.key == "location":
                        existing_external_files.add(output_path.parent / entry.value)

        model_proto = onnx.load(str(output_path), load_external_data=True)
        _consolidate_external_data(model_proto, output_path, data_path.name, existing_external_files)


def _consolidate_external_data(
    model_proto,
    output_path: Path,
    data_filename: str,
    existing_external_files: set[Path] | None = None,
) -> None:
    """Consolidate external tensor data into a single sidecar file."""
    import onnx

    stale_files = set(existing_external_files or ())
    for init in model_proto.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            for entry in init.external_data:
                if entry.key == "location":
                    stale_files.add(output_path.parent / entry.value)

    tmp_onnx = output_path.with_suffix(".tmp.onnx")
    tmp_data = output_path.parent / (data_filename + ".tmp")
    if tmp_data.exists():
        tmp_data.unlink()

    onnx.save_model(
        model_proto,
        str(tmp_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=tmp_data.name,
        size_threshold=1024,
        convert_attribute=False,
    )

    for stale in stale_files:
        if stale.exists() and stale.resolve() not in {tmp_onnx.resolve(), tmp_data.resolve()}:
            stale.unlink()

    final_data = output_path.parent / data_filename
    if final_data.exists():
        final_data.unlink()
    tmp_data.rename(final_data)

    reloaded = onnx.load(str(tmp_onnx), load_external_data=False)
    for init in reloaded.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            for entry in init.external_data:
                if entry.key == "location" and entry.value == tmp_data.name:
                    entry.value = data_filename
    onnx.save_model(reloaded, str(output_path), save_as_external_data=False)
    tmp_onnx.unlink(missing_ok=True)


def _build_sample_inputs(
    framework: nn.Module,
    image_size: Tuple[int, int],
    num_views: int,
    instruction: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    h, w = int(image_size[0]), int(image_size[1])
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)) for _ in range(num_views)]
    qwen_inputs = framework.qwen_vl_interface.build_qwenvl_inputs(images=[imgs], instructions=[instruction])
    return {k: v.to(device) for k, v in qwen_inputs.items() if isinstance(v, torch.Tensor)}


def _compute_position_ids_tensor(
    vlm_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor],
    mrope_cfg: Optional[Dict[str, int]],
) -> Optional[torch.Tensor]:
    inner = _get_vlm_backbone(vlm_model)
    if hasattr(inner, "get_rope_index"):
        pos_ids, _ = inner.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
        return pos_ids.to(device=input_ids.device, dtype=torch.long)
    if mrope_cfg is not None:
        pos_np = compute_qwen_vl_mrope_position_ids(
            _torch_to_numpy(input_ids),
            _torch_to_numpy(attention_mask),
            _torch_to_numpy(image_grid_thw) if image_grid_thw is not None else None,
            **mrope_cfg,
        )
        return torch.from_numpy(pos_np).to(device=input_ids.device, dtype=torch.long)
    return None


def export_qwen_groot_onnx(
    framework: nn.Module,
    output_dir: str | Path,
    *,
    image_size: Tuple[int, int] = (224, 224),
    num_views: int = 1,
    instruction: str = "pick up the object and place it on the plate",
    use_state: Optional[bool] = None,
    state_seq_len: int = 1,
    dtype: str | torch.dtype = "fp32",
    opset_version: int = 17,
    device: str | torch.device = "cpu",
    vlm_attn_implementation: str = "eager",
    dit_eager_attention: bool = True,
    dynamic_vlm_seq: bool = True,
    dynamic_action_batch: bool = True,
    consolidate_vlm_external_data: bool = True,
    sample_qwen_inputs: Optional[Dict[str, torch.Tensor]] = None,
) -> ExportResult:
    """Export a ``QwenGR00T`` framework into two ONNX graphs plus ``export_meta.json``."""
    target_dtype, dtype_name = _resolve_torch_dtype(dtype)
    target_device = torch.device(device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    framework.eval()
    framework.to(device=target_device, dtype=target_dtype)

    if sample_qwen_inputs is None:
        qwen_inputs = _build_sample_inputs(
            framework=framework,
            image_size=image_size,
            num_views=num_views,
            instruction=instruction,
            device=target_device,
        )
    else:
        qwen_inputs = {k: v.to(target_device) for k, v in sample_qwen_inputs.items()}

    vlm_model = framework.qwen_vl_interface.model
    has_vision = "pixel_values" in qwen_inputs and "image_grid_thw" in qwen_inputs
    input_ids = qwen_inputs["input_ids"].to(dtype=torch.long)
    attention_mask = qwen_inputs["attention_mask"].to(dtype=torch.long)
    pixel_values = qwen_inputs["pixel_values"].to(device=target_device, dtype=target_dtype) if has_vision else None
    image_grid_thw = qwen_inputs["image_grid_thw"].to(device=target_device, dtype=torch.long) if has_vision else None

    mrope_cfg = _extract_mrope_config(vlm_model)
    position_ids = _compute_position_ids_tensor(vlm_model, input_ids, attention_mask, image_grid_thw, mrope_cfg)
    has_position_ids = position_ids is not None

    # Use 4D causal mask when wrapping HF Qwen-VL models (has language_model attr)
    use_4d_mask = hasattr(_get_vlm_backbone(vlm_model), "language_model")

    with _export_safe_attention(framework, vlm_attn=vlm_attn_implementation, dit_eager=dit_eager_attention):
        skip_final_norm = _detect_skip_final_norm(
            vlm_model,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                **({"pixel_values": pixel_values, "image_grid_thw": image_grid_thw} if has_vision else {}),
            },
        )

        vlm_wrapper = QwenGR00TVLMEncoderWrapper(
            vlm_model,
            include_vision_inputs=has_vision,
            include_position_ids=has_position_ids,
            skip_final_norm=skip_final_norm,
            use_4d_causal_mask=use_4d_mask,
            fixed_image_grid_thw=image_grid_thw,
        ).to(device=target_device, dtype=target_dtype)
        vlm_wrapper.eval()

        vlm_args_list: List[torch.Tensor] = [input_ids, attention_mask]
        vlm_input_names: List[str] = ["input_ids", "attention_mask"]
        vlm_dynamic_axes: Dict[str, Dict[int, str]] | None = (
            {
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "vl_embs": {0: "batch", 1: "seq_len"},
            }
            if dynamic_vlm_seq
            else None
        )
        if has_position_ids:
            vlm_args_list.append(position_ids)
            vlm_input_names.append("position_ids")
            if vlm_dynamic_axes is not None:
                vlm_dynamic_axes["position_ids"] = {1: "batch", 2: "seq_len"}
        if has_vision:
            # `image_grid_thw` is baked as a constant buffer inside vlm_wrapper
            # because Qwen-VL's ViT statically slices by grid_thw during tracing;
            # omitting it as a graph input also avoids TensorRT shape-tensor profile errors.
            vlm_args_list.append(pixel_values)
            vlm_input_names.append("pixel_values")
            fixed_grid_thw = image_grid_thw.detach().cpu().tolist()
            pixel_values_shape = list(pixel_values.shape)
        else:
            fixed_grid_thw = None
            pixel_values_shape = None

        vlm_args = tuple(vlm_args_list)

        action_head = framework.action_model
        has_state_encoder = getattr(action_head, "state_encoder", None) is not None
        export_use_state = has_state_encoder if use_state is None else bool(use_state)
        action_step_wrapper = QwenGR00TActionHeadStepWrapper(action_head, use_state=export_use_state).to(
            device=target_device, dtype=target_dtype
        )
        action_step_wrapper.eval()

        vlm_onnx_path = out_dir / VLM_ONNX_FILENAME
        action_onnx_path = out_dir / ACTION_HEAD_ONNX_FILENAME

        vlm_bytes = sum(p.numel() * p.element_size() for p in vlm_wrapper.parameters())
        need_vlm_external = consolidate_vlm_external_data and (vlm_bytes > 1_500_000_000)

        with torch.no_grad():
            sample_vl_embs = vlm_wrapper(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

            # Build an explicit positional-arg trampoline so torch.onnx.export maps
            # args cleanly regardless of optional position_ids / vision inputs.
            class _PositionalVLMExportAdapter(nn.Module):
                def __init__(self, wrapped: QwenGR00TVLMEncoderWrapper, names: Sequence[str]):
                    super().__init__()
                    self.wrapped = wrapped
                    self.names = list(names)

                def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
                    kw = dict(zip(self.names, tensors, strict=True))
                    return self.wrapped(**kw)

            vlm_export_mod = _PositionalVLMExportAdapter(vlm_wrapper, vlm_input_names).eval()
            _export_onnx_module(
                module=vlm_export_mod,
                args=vlm_args,
                output_path=vlm_onnx_path,
                input_names=vlm_input_names,
                output_names=["vl_embs"],
                dynamic_axes=vlm_dynamic_axes,
                opset_version=opset_version,
                use_external_data=need_vlm_external,
            )

            batch_size = sample_vl_embs.shape[0]
            action_horizon = int(action_head.action_horizon)
            action_dim = int(action_head.action_dim)
            enc_mask_bool = attention_mask.to(dtype=torch.bool)
            noisy_actions = torch.zeros(
                (batch_size, action_horizon, action_dim),
                device=target_device,
                dtype=target_dtype,
            )
            timestep = torch.zeros((batch_size,), device=target_device, dtype=torch.long)

            action_input_names = ["vl_embs", "encoder_attention_mask", "noisy_actions", "timestep"]
            action_dynamic_axes: Dict[str, Dict[int, str]] | None = (
                {
                    "vl_embs": {0: "batch", 1: "seq_len"},
                    "encoder_attention_mask": {0: "batch", 1: "seq_len"},
                    "noisy_actions": {0: "batch"},
                    "timestep": {0: "batch"},
                    "pred_velocity": {0: "batch"},
                }
                if dynamic_action_batch
                else None
            )

            if export_use_state:
                state_dim = int(action_head.config.state_dim)
                sample_state = torch.zeros(
                    (batch_size, int(state_seq_len), state_dim),
                    device=target_device,
                    dtype=target_dtype,
                )
                action_args: tuple[torch.Tensor, ...] = (
                    sample_vl_embs,
                    enc_mask_bool,
                    noisy_actions,
                    timestep,
                    sample_state,
                )
                action_input_names.append("state")
                if action_dynamic_axes is not None:
                    action_dynamic_axes["state"] = {0: "batch"}
            else:
                state_dim = 0
                action_args = (sample_vl_embs, enc_mask_bool, noisy_actions, timestep)

            _export_onnx_module(
                module=action_step_wrapper,
                args=action_args,
                output_path=action_onnx_path,
                input_names=action_input_names,
                output_names=["pred_velocity"],
                dynamic_axes=action_dynamic_axes,
                opset_version=opset_version,
                use_external_data=False,
            )

    metadata: Dict[str, Any] = {
        "format_version": EXPORT_FORMAT_VERSION,
        "framework": "QwenGR00T",
        "vlm_model_class": type(vlm_model).__name__,
        "vlm_onnx": VLM_ONNX_FILENAME,
        "action_head_onnx": ACTION_HEAD_ONNX_FILENAME,
        "dtype": dtype_name,
        "opset_version": int(opset_version),
        "vlm_attn_implementation": vlm_attn_implementation,
        "dit_eager_attention": bool(dit_eager_attention),
        "skip_final_norm": bool(skip_final_norm),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "num_views": int(num_views),
        "has_vision_inputs": has_vision,
        "has_position_ids": has_position_ids,
        "mrope_config": mrope_cfg,
        "fixed_image_grid_thw": fixed_grid_thw,
        "pixel_values_shape": pixel_values_shape,
        "vlm_input_names": vlm_input_names,
        "vlm_output_names": ["vl_embs"],
        "vl_hidden_dim": int(sample_vl_embs.shape[-1]),
        "action_head_input_names": action_input_names,
        "action_head_output_names": ["pred_velocity"],
        "action_horizon": int(action_head.action_horizon),
        "action_dim": int(action_head.action_dim),
        "use_state": export_use_state,
        "state_dim": state_dim,
        "state_seq_len": int(state_seq_len) if export_use_state else 0,
        "num_inference_timesteps": int(action_head.num_inference_timesteps),
        "num_timestep_buckets": int(action_head.num_timestep_buckets),
    }
    meta_path = out_dir / META_FILENAME
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return ExportResult(
        output_dir=str(out_dir),
        vlm_onnx_path=str(vlm_onnx_path),
        action_head_onnx_path=str(action_onnx_path),
        meta_path=str(meta_path),
        metadata=metadata,
    )


def _numpy_dtype_from_name(dtype_name: str) -> np.dtype:
    if dtype_name == "fp16":
        return np.dtype(np.float16)
    return np.dtype(np.float32)


class QwenGR00TONNXPolicy:
    """ONNX Runtime (CPU / CUDA / TensorRT EP) runner for exported ``QwenGR00T`` graphs.

    Computes 3D mRoPE ``position_ids`` in pure NumPy from ``export_meta.json`` when
    not supplied explicitly, so deployment does not require PyTorch model weights.
    """

    def __init__(
        self,
        export_dir: str | Path,
        *,
        providers: Optional[Sequence[Any]] = None,
        vlm_providers: Optional[Sequence[Any]] = None,
        action_providers: Optional[Sequence[Any]] = None,
        qwen_vl_interface: Any = None,
        obs_image_size: Optional[Sequence[int]] = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("QwenGR00TONNXPolicy requires `onnxruntime` (or `onnxruntime-gpu`).") from exc

        self.export_dir = Path(export_dir)
        meta_path = self.export_dir / META_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing `{META_FILENAME}` in `{self.export_dir}`.")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        if providers is None:
            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            if not providers:
                providers = ["CPUExecutionProvider"]

        eff_vlm_providers = list(vlm_providers if vlm_providers is not None else providers)
        eff_action_providers = list(action_providers if action_providers is not None else providers)

        vlm_opts = ort.SessionOptions()
        vlm_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        action_opts = ort.SessionOptions()
        action_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.vlm_session = ort.InferenceSession(
            str(self.export_dir / self.metadata["vlm_onnx"]),
            sess_options=vlm_opts,
            providers=eff_vlm_providers,
        )
        self.action_session = ort.InferenceSession(
            str(self.export_dir / self.metadata["action_head_onnx"]),
            sess_options=action_opts,
            providers=eff_action_providers,
        )
        self.vlm_providers = self.vlm_session.get_providers()
        self.action_providers = self.action_session.get_providers()
        self.providers = self.vlm_providers
        self.qwen_vl_interface = qwen_vl_interface
        self.obs_image_size = (
            tuple(int(x) for x in obs_image_size)
            if obs_image_size is not None
            else tuple(int(x) for x in self.metadata["image_size"])
        )
        self.float_dtype = _numpy_dtype_from_name(self.metadata["dtype"])

    def _prepare_vlm_feed(self, qwen_inputs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        expected_grid = self.metadata.get("fixed_image_grid_thw")
        if expected_grid is not None and "image_grid_thw" in qwen_inputs and qwen_inputs["image_grid_thw"] is not None:
            actual_grid_val = qwen_inputs["image_grid_thw"]
            actual_grid = (
                _torch_to_numpy(actual_grid_val)
                if isinstance(actual_grid_val, torch.Tensor)
                else np.asarray(actual_grid_val)
            ).tolist()
            if actual_grid != expected_grid:
                raise ValueError(
                    f"Input `image_grid_thw` {actual_grid} does not match exported fixed grid "
                    f"{expected_grid} (image_size={self.metadata['image_size']}, "
                    f"num_views={self.metadata['num_views']}). Re-export for the target resolution/view count."
                )

        feed: Dict[str, np.ndarray] = {}
        for name in self.metadata["vlm_input_names"]:
            if name == "position_ids" and "position_ids" not in qwen_inputs:
                mrope_cfg = self.metadata.get("mrope_config")
                if not mrope_cfg:
                    raise KeyError("`position_ids` is required by vlm_encoder.onnx but `mrope_config` is missing.")
                ids_np = (
                    _torch_to_numpy(qwen_inputs["input_ids"])
                    if isinstance(qwen_inputs["input_ids"], torch.Tensor)
                    else np.asarray(qwen_inputs["input_ids"])
                )
                att_np = (
                    _torch_to_numpy(qwen_inputs["attention_mask"])
                    if isinstance(qwen_inputs["attention_mask"], torch.Tensor)
                    else np.asarray(qwen_inputs["attention_mask"])
                )
                grid_val = qwen_inputs.get("image_grid_thw")
                grid_np = (
                    _torch_to_numpy(grid_val)
                    if isinstance(grid_val, torch.Tensor)
                    else (np.asarray(grid_val) if grid_val is not None else None)
                )
                feed["position_ids"] = compute_qwen_vl_mrope_position_ids(ids_np, att_np, grid_np, **mrope_cfg)
                continue

            val = qwen_inputs[name]
            arr = _torch_to_numpy(val) if isinstance(val, torch.Tensor) else np.asarray(val)
            if name in ("input_ids", "attention_mask", "position_ids", "image_grid_thw"):
                arr = arr.astype(np.int64, copy=False)
            else:
                arr = arr.astype(self.float_dtype, copy=False)
            feed[name] = arr
        return feed

    def encode_vlm(self, qwen_inputs: Dict[str, Any]) -> np.ndarray:
        feed = self._prepare_vlm_feed(qwen_inputs)
        return self.vlm_session.run(["vl_embs"], feed)[0]

    def denoise_step(
        self,
        vl_embs: np.ndarray,
        encoder_attention_mask: np.ndarray,
        noisy_actions: np.ndarray,
        timestep: np.ndarray,
        state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        feed: Dict[str, np.ndarray] = {
            "vl_embs": np.asarray(vl_embs, dtype=self.float_dtype),
            "encoder_attention_mask": np.asarray(encoder_attention_mask, dtype=np.bool_),
            "noisy_actions": np.asarray(noisy_actions, dtype=self.float_dtype),
            "timestep": np.asarray(timestep, dtype=np.int64),
        }
        if self.metadata["use_state"]:
            if state is None:
                raise ValueError("This exported action_head.onnx requires `state` input.")
            feed["state"] = np.asarray(state, dtype=self.float_dtype)
        return self.action_session.run(["pred_velocity"], feed)[0]

    def predict_action_from_tensors(
        self,
        qwen_inputs: Dict[str, Any],
        *,
        state: Optional[np.ndarray | torch.Tensor] = None,
        num_inference_timesteps: Optional[int] = None,
        init_noise: Optional[np.ndarray | torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        vl_embs = self.encode_vlm(qwen_inputs)
        attn_mask = qwen_inputs["attention_mask"]
        enc_mask = (_torch_to_numpy(attn_mask) if isinstance(attn_mask, torch.Tensor) else np.asarray(attn_mask)).astype(
            np.bool_, copy=False
        )

        batch_size = vl_embs.shape[0]
        action_horizon = int(self.metadata["action_horizon"])
        action_dim = int(self.metadata["action_dim"])
        num_steps = (
            int(num_inference_timesteps)
            if num_inference_timesteps is not None
            else int(self.metadata["num_inference_timesteps"])
        )
        num_buckets = int(self.metadata["num_timestep_buckets"])

        if init_noise is None:
            actions = np.random.standard_normal((batch_size, action_horizon, action_dim)).astype(self.float_dtype)
        else:
            arr = _torch_to_numpy(init_noise) if isinstance(init_noise, torch.Tensor) else np.asarray(init_noise)
            actions = arr.astype(self.float_dtype, copy=True)

        state_arr: Optional[np.ndarray] = None
        if state is not None:
            state_arr = (_torch_to_numpy(state) if isinstance(state, torch.Tensor) else np.asarray(state)).astype(
                self.float_dtype, copy=False
            )

        dt = np.asarray(1.0 / float(num_steps), dtype=self.float_dtype)
        for step_idx in range(num_steps):
            t_cont = step_idx / float(num_steps)
            t_disc = int(t_cont * num_buckets)
            t_arr = np.full((batch_size,), t_disc, dtype=np.int64)
            pred_vel = self.denoise_step(
                vl_embs=vl_embs,
                encoder_attention_mask=enc_mask,
                noisy_actions=actions,
                timestep=t_arr,
                state=state_arr,
            )
            actions = (actions + dt * pred_vel).astype(self.float_dtype, copy=False)

        return {"normalized_actions": actions, "vl_embs": vl_embs}

    def predict_action(
        self,
        examples: List[dict] | dict,
        *,
        num_inference_timesteps: Optional[int] = None,
        init_noise: Optional[np.ndarray | torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        if self.qwen_vl_interface is None:
            raise RuntimeError(
                "QwenGR00TONNXPolicy.predict_action() requires `qwen_vl_interface` for preprocessing. "
                "Either pass `qwen_vl_interface=...` or call `predict_action_from_tensors(...)` directly."
            )
        if not isinstance(examples, list):
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = np.array([example["state"] for example in examples]) if "state" in examples[0] else None

        if self.obs_image_size:
            batch_images = resize_images(batch_images, target_size=self.obs_image_size)
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        out = self.predict_action_from_tensors(
            qwen_inputs,
            state=state,
            num_inference_timesteps=num_inference_timesteps,
            init_noise=init_noise,
        )
        return {"normalized_actions": out["normalized_actions"]}


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom == 0.0:
        return 1.0 if np.allclose(a_flat, b_flat) else 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def verify_qwen_groot_onnx(
    framework: nn.Module,
    export_dir: str | Path,
    *,
    qwen_inputs: Optional[Dict[str, torch.Tensor]] = None,
    state: Optional[torch.Tensor] = None,
    providers: Optional[Sequence[Any]] = None,
    vlm_providers: Optional[Sequence[Any]] = None,
    action_providers: Optional[Sequence[Any]] = None,
    device: str | torch.device = "cpu",
    num_inference_timesteps: Optional[int] = None,
    seed: int = 42,
) -> VerificationReport:
    """Compare PyTorch ``QwenGR00T`` (full model forward) against exported ONNX Runtime outputs."""
    policy = QwenGR00TONNXPolicy(
        export_dir,
        providers=providers,
        vlm_providers=vlm_providers,
        action_providers=action_providers,
    )
    meta = policy.metadata
    target_dtype, _ = _resolve_torch_dtype(meta["dtype"])
    target_device = torch.device(device)

    framework.eval()
    framework.to(device=target_device, dtype=target_dtype)

    if qwen_inputs is None:
        qwen_inputs = _build_sample_inputs(
            framework=framework,
            image_size=tuple(meta["image_size"]),
            num_views=int(meta["num_views"]),
            instruction="pick up the object and place it on the plate",
            device=target_device,
        )
    else:
        qwen_inputs = {k: v.to(target_device) for k, v in qwen_inputs.items()}

    if meta["use_state"] and state is None:
        rng = np.random.default_rng(seed)
        state = torch.from_numpy(
            rng.standard_normal((qwen_inputs["input_ids"].shape[0], meta["state_seq_len"], meta["state_dim"]))
        ).to(device=target_device, dtype=target_dtype)
    elif state is not None:
        state = state.to(device=target_device, dtype=target_dtype)

    action_wrapper = QwenGR00TActionHeadStepWrapper(
        framework.action_model,
        use_state=bool(meta["use_state"]),
    ).to(device=target_device, dtype=target_dtype)

    num_steps = int(num_inference_timesteps or meta["num_inference_timesteps"])
    num_buckets = int(meta["num_timestep_buckets"])
    batch_size = int(qwen_inputs["input_ids"].shape[0])
    action_horizon = int(meta["action_horizon"])
    action_dim = int(meta["action_dim"])

    gen = torch.Generator(device="cpu").manual_seed(seed)
    init_noise = torch.randn((batch_size, action_horizon, action_dim), generator=gen, dtype=torch.float32).to(
        device=target_device, dtype=target_dtype
    )

    # Compare directly against the unmodified PyTorch Qwen-VL forward (matching QwenGR00T.predict_action)
    vlm_call_kwargs: Dict[str, Any] = {
        "input_ids": qwen_inputs["input_ids"].to(torch.long),
        "attention_mask": qwen_inputs["attention_mask"].to(torch.long),
        "use_cache": False,
        "output_attentions": False,
        "output_hidden_states": True,
        "return_dict": True,
    }
    if meta["has_vision_inputs"]:
        vlm_call_kwargs["pixel_values"] = qwen_inputs["pixel_values"].to(target_dtype)
        vlm_call_kwargs["image_grid_thw"] = qwen_inputs["image_grid_thw"].to(torch.long)

    with torch.no_grad():
        pt_vl_embs = framework.qwen_vl_interface.model(**vlm_call_kwargs).hidden_states[-1]
        enc_mask = qwen_inputs["attention_mask"].to(torch.bool)
        t0 = torch.zeros((batch_size,), device=target_device, dtype=torch.long)
        pt_step0 = action_wrapper(pt_vl_embs, enc_mask, init_noise, t0, state)

        pt_actions = init_noise.clone()
        dt = 1.0 / float(num_steps)
        for step_idx in range(num_steps):
            t_disc = int((step_idx / float(num_steps)) * num_buckets)
            t_tensor = torch.full((batch_size,), t_disc, device=target_device, dtype=torch.long)
            vel = action_wrapper(pt_vl_embs, enc_mask, pt_actions, t_tensor, state)
            pt_actions = pt_actions + dt * vel

    ort_vl_embs = policy.encode_vlm(qwen_inputs)
    ort_step0 = policy.denoise_step(
        vl_embs=_torch_to_numpy(pt_vl_embs),
        encoder_attention_mask=_torch_to_numpy(enc_mask),
        noisy_actions=_torch_to_numpy(init_noise),
        timestep=np.zeros((batch_size,), dtype=np.int64),
        state=_torch_to_numpy(state) if state is not None else None,
    )
    ort_e2e = policy.predict_action_from_tensors(
        qwen_inputs,
        state=state,
        num_inference_timesteps=num_steps,
        init_noise=init_noise,
    )["normalized_actions"]

    raw_vlm_diff = np.abs(_torch_to_numpy(pt_vl_embs).astype(np.float64) - ort_vl_embs.astype(np.float64))
    valid_mask = _torch_to_numpy(enc_mask).astype(np.bool_)
    vlm_diff = raw_vlm_diff[valid_mask] if valid_mask.any() else raw_vlm_diff
    step_diff = np.abs(_torch_to_numpy(pt_step0).astype(np.float64) - ort_step0.astype(np.float64))
    e2e_diff = np.abs(_torch_to_numpy(pt_actions).astype(np.float64) - ort_e2e.astype(np.float64))

    return VerificationReport(
        vlm_max_abs_diff=float(vlm_diff.max()),
        vlm_mean_abs_diff=float(vlm_diff.mean()),
        action_step_max_abs_diff=float(step_diff.max()),
        action_step_mean_abs_diff=float(step_diff.mean()),
        e2e_max_abs_diff=float(e2e_diff.max()),
        e2e_mean_abs_diff=float(e2e_diff.mean()),
        e2e_cosine_sim=_cosine_similarity(_torch_to_numpy(pt_actions), ort_e2e),
        num_inference_timesteps=num_steps,
        providers=policy.providers,
    )


def benchmark_qwen_groot_onnx(
    export_dir: str | Path,
    qwen_inputs: Dict[str, Any],
    *,
    state: Optional[np.ndarray | torch.Tensor] = None,
    providers: Optional[Sequence[Any]] = None,
    vlm_providers: Optional[Sequence[Any]] = None,
    action_providers: Optional[Sequence[Any]] = None,
    warmup: int = 5,
    iters: int = 20,
    num_inference_timesteps: Optional[int] = None,
) -> Dict[str, Any]:
    """Benchmark Stage 1 (VLM), Stage 2 (Euler loop), and E2E latencies in ms."""
    policy = QwenGR00TONNXPolicy(
        export_dir,
        providers=providers,
        vlm_providers=vlm_providers,
        action_providers=action_providers,
    )
    meta = policy.metadata
    num_steps = int(num_inference_timesteps or meta["num_inference_timesteps"])
    num_buckets = int(meta["num_timestep_buckets"])
    ids_val = qwen_inputs["input_ids"]
    batch_size = int((_torch_to_numpy(ids_val) if isinstance(ids_val, torch.Tensor) else np.asarray(ids_val)).shape[0])
    init_noise = np.zeros((batch_size, int(meta["action_horizon"]), int(meta["action_dim"])), dtype=policy.float_dtype)
    enc_mask = (
        _torch_to_numpy(qwen_inputs["attention_mask"])
        if isinstance(qwen_inputs["attention_mask"], torch.Tensor)
        else np.asarray(qwen_inputs["attention_mask"])
    ).astype(np.bool_, copy=False)
    state_arr = (
        (_torch_to_numpy(state) if isinstance(state, torch.Tensor) else np.asarray(state)).astype(
            policy.float_dtype, copy=False
        )
        if state is not None
        else None
    )

    for _ in range(warmup):
        policy.predict_action_from_tensors(
            qwen_inputs, state=state_arr, num_inference_timesteps=num_steps, init_noise=init_noise
        )

    vlm_ms: list[float] = []
    action_ms: list[float] = []
    e2e_ms: list[float] = []
    dt = np.asarray(1.0 / float(num_steps), dtype=policy.float_dtype)

    for _ in range(iters):
        t0 = time.perf_counter()
        vl_embs = policy.encode_vlm(qwen_inputs)
        t1 = time.perf_counter()
        actions = init_noise.copy()
        for step_idx in range(num_steps):
            t_arr = np.full((batch_size,), int((step_idx / float(num_steps)) * num_buckets), dtype=np.int64)
            vel = policy.denoise_step(vl_embs, enc_mask, actions, t_arr, state_arr)
            actions = (actions + dt * vel).astype(policy.float_dtype, copy=False)
        t2 = time.perf_counter()
        vlm_ms.append((t1 - t0) * 1000.0)
        action_ms.append((t2 - t1) * 1000.0)
        e2e_ms.append((t2 - t0) * 1000.0)

    def _stats(arr: list[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {"mean_ms": float(a.mean()), "p50_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95))}

    return {
        "providers": policy.providers,
        "num_inference_timesteps": num_steps,
        "vlm_encoder": _stats(vlm_ms),
        "action_head_total": _stats(action_ms),
        "e2e": _stats(e2e_ms),
    }
