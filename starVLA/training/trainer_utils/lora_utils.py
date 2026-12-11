# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Opt-in PEFT/LoRA support for StarVLA VLM backbones.

This module centralizes:
  - Parsing ``framework.vlm.lora`` configuration (disabled by default)
  - Wrapping a framework's VLM backbone with PEFT LoRA
  - Saving and loading joint checkpoints when a VLM uses LoRA while
    non-VLM modules (e.g., ``action_model``) are trained end-to-end
  - Optional ``merge_and_unload`` for zero-overhead inference
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

LORA_MANIFEST_VERSION = 1
LORA_MANIFEST_FILENAME = "lora_manifest.json"
VLM_ADAPTER_DIRNAME = "vlm_adapter"
NON_VLM_WEIGHTS_PT = "non_vlm_trainable.pt"
NON_VLM_WEIGHTS_SAFETENSORS = "non_vlm_trainable.safetensors"

DEFAULT_VLM_ATTR_CANDIDATES: tuple[str, ...] = ("qwen_vl_interface.model",)
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class VlmLoraConfig:
    """Configuration for opt-in VLM LoRA fine-tuning."""

    enabled: bool = False
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules: list[str] | str = field(default_factory=lambda: list(DEFAULT_LORA_TARGET_MODULES))
    modules_to_save: list[str] | None = None
    target_attr: str | None = None
    save_adapter_only: bool = True
    merge_on_load: bool = False


def _import_peft():
    try:
        import peft
    except ImportError as exc:
        raise ImportError("VLM LoRA support requires the `peft` package. Install it with `pip install peft`.") from exc
    return peft


def _cfg_get(node: Any, key: str, default: Any = None) -> Any:
    """Safely read ``key`` from dict / OmegaConf / AccessTrackedConfig."""
    if node is None:
        return default
    if isinstance(node, Mapping):
        return node.get(key, default)
    getter = getattr(node, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except Exception:
            pass
    return getattr(node, key, default)


def _to_plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _to_plain(v) for k, v in value.items()}
    return value


def get_vlm_lora_config(cfg: Any) -> VlmLoraConfig:
    """Extract :class:`VlmLoraConfig` from ``cfg.framework.vlm.lora``.

    Explicitly accesses every field on the config node when ``enabled`` is True
    so that :class:`AccessTrackedConfig` persists all LoRA settings into
    ``config.yaml``.
    """
    framework_cfg = _cfg_get(cfg, "framework", None)
    vlm_cfg = _cfg_get(framework_cfg, "vlm", None)
    lora_node = _cfg_get(vlm_cfg, "lora", None)
    if lora_node is None:
        return VlmLoraConfig(enabled=False)

    enabled = bool(_cfg_get(lora_node, "enabled", False))
    if not enabled:
        return VlmLoraConfig(enabled=False)

    raw_target_modules = _to_plain(_cfg_get(lora_node, "target_modules", list(DEFAULT_LORA_TARGET_MODULES)))
    if isinstance(raw_target_modules, str):
        target_modules: list[str] | str = raw_target_modules
    elif isinstance(raw_target_modules, Sequence):
        target_modules = [str(m) for m in raw_target_modules]
    else:
        raise TypeError(
            f"framework.vlm.lora.target_modules must be a string or list of strings, got {type(raw_target_modules)}"
        )

    raw_modules_to_save = _to_plain(_cfg_get(lora_node, "modules_to_save", None))
    modules_to_save = [str(m) for m in raw_modules_to_save] if raw_modules_to_save is not None else None

    target_attr = _cfg_get(lora_node, "target_attr", None)
    if target_attr is not None:
        target_attr = str(target_attr).strip() or None

    return VlmLoraConfig(
        enabled=True,
        r=int(_cfg_get(lora_node, "r", 16)),
        lora_alpha=int(_cfg_get(lora_node, "lora_alpha", 32)),
        lora_dropout=float(_cfg_get(lora_node, "lora_dropout", 0.05)),
        bias=str(_cfg_get(lora_node, "bias", "none")),
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        target_attr=target_attr,
        save_adapter_only=bool(_cfg_get(lora_node, "save_adapter_only", True)),
        merge_on_load=bool(_cfg_get(lora_node, "merge_on_load", False)),
    )


def _get_parent_and_attr(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str, nn.Module]:
    parts = dotted_path.split(".")
    parent: Any = root
    for part in parts[:-1]:
        if not hasattr(parent, part):
            raise AttributeError(f"Module path `{dotted_path}` not found (missing `{part}`).")
        parent = getattr(parent, part)
    attr_name = parts[-1]
    if not hasattr(parent, attr_name):
        raise AttributeError(f"Module path `{dotted_path}` not found (missing `{attr_name}`).")
    target = getattr(parent, attr_name)
    if not isinstance(target, nn.Module):
        raise TypeError(f"Attribute `{dotted_path}` is not an nn.Module (got {type(target).__name__}).")
    return parent, attr_name, target


def resolve_vlm_target(model: nn.Module, target_attr: str | None = None) -> tuple[nn.Module, str, nn.Module, str]:
    """Locate the VLM submodule on ``model`` to wrap with LoRA."""
    if target_attr:
        parent, attr_name, target = _get_parent_and_attr(model, target_attr)
        return parent, attr_name, target, target_attr

    recorded = getattr(model, "_vlm_lora_target_attr", None)
    if recorded:
        parent, attr_name, target = _get_parent_and_attr(model, recorded)
        return parent, attr_name, target, recorded

    for candidate in DEFAULT_VLM_ATTR_CANDIDATES:
        try:
            parent, attr_name, target = _get_parent_and_attr(model, candidate)
            return parent, attr_name, target, candidate
        except (AttributeError, TypeError):
            continue

    raise AttributeError(
        f"Could not automatically locate a VLM module on {type(model).__name__}. "
        f"Checked {DEFAULT_VLM_ATTR_CANDIDATES}; set `framework.vlm.lora.target_attr` explicitly."
    )


def _is_peft_model(module: nn.Module) -> bool:
    return hasattr(module, "peft_config") and hasattr(module, "save_pretrained")


def is_vlm_lora_applied(model: nn.Module, target_attr: str | None = None) -> bool:
    """Return True if the model's VLM backbone is currently wrapped by PEFT."""
    try:
        _, _, target, _ = resolve_vlm_target(model, target_attr=target_attr)
    except AttributeError:
        return False
    return _is_peft_model(target)


def validate_lora_freeze_config(cfg: Any, target_attr: str | None = None) -> None:
    """Fail fast if ``trainer.freeze_modules`` would freeze the LoRA-adapted VLM."""
    lora_cfg = get_vlm_lora_config(cfg)
    if not lora_cfg.enabled:
        return
    trainer_cfg = _cfg_get(cfg, "trainer", None)
    freeze_modules = _cfg_get(trainer_cfg, "freeze_modules", "")
    if not isinstance(freeze_modules, str) or not freeze_modules.strip():
        return

    resolved_attr = target_attr or lora_cfg.target_attr or DEFAULT_VLM_ATTR_CANDIDATES[0]
    patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()]
    for pattern in patterns:
        if resolved_attr == pattern or resolved_attr.startswith(pattern + "."):
            raise ValueError(
                f"Conflicting config: `framework.vlm.lora.enabled=true` (target `{resolved_attr}`) "
                f"cannot be combined with `trainer.freeze_modules` containing `{pattern}`, which would "
                "freeze the LoRA adapters too. Set `trainer.freeze_modules: ''` (PEFT already freezes "
                "non-LoRA VLM base weights automatically)."
            )


def apply_vlm_lora(model: nn.Module, cfg: Any) -> nn.Module:
    """Wrap the framework's VLM backbone with PEFT LoRA when enabled in ``cfg``.

    Non-VLM modules (such as ``action_model``) keep their existing
    ``requires_grad`` flags untouched. Calling this function is a no-op when
    ``framework.vlm.lora.enabled`` is False and idempotent when already applied.
    """
    lora_cfg = get_vlm_lora_config(cfg)
    if not lora_cfg.enabled:
        return model

    peft = _import_peft()
    parent, attr_name, target_module, dotted_path = resolve_vlm_target(model, target_attr=lora_cfg.target_attr)
    validate_lora_freeze_config(cfg, target_attr=dotted_path)
    if _is_peft_model(target_module):
        model._vlm_lora_target_attr = dotted_path
        return model

    peft_cfg = peft.LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        target_modules=lora_cfg.target_modules,
        modules_to_save=lora_cfg.modules_to_save,
    )
    peft_model = peft.get_peft_model(target_module, peft_cfg)
    setattr(parent, attr_name, peft_model)
    model._vlm_lora_target_attr = dotted_path

    trainable_vlm = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_vlm = sum(p.numel() for p in peft_model.parameters())
    logger.info(
        f"Applied VLM LoRA to `{dotted_path}` "
        f"(r={lora_cfg.r}, alpha={lora_cfg.lora_alpha}, target_modules={lora_cfg.target_modules}): "
        f"{trainable_vlm / 1e6:.3f}M / {total_vlm / 1e6:.3f}M trainable VLM params"
    )
    return model


def merge_vlm_lora(model: nn.Module, target_attr: str | None = None) -> nn.Module:
    """Merge VLM LoRA adapters into the base weights and unwrap the PeftModel."""
    parent, attr_name, target_module, dotted_path = resolve_vlm_target(model, target_attr=target_attr)
    if not _is_peft_model(target_module):
        return model
    merged = target_module.merge_and_unload()
    setattr(parent, attr_name, merged)
    logger.info(f"Merged and unloaded VLM LoRA adapter on `{dotted_path}`.")
    return model


def is_lora_checkpoint_dir(checkpoint_path: str | os.PathLike[str] | None) -> bool:
    """Return True if ``checkpoint_path`` is a joint LoRA checkpoint directory."""
    if not checkpoint_path:
        return False
    p = Path(checkpoint_path)
    return p.is_dir() and (p / LORA_MANIFEST_FILENAME).is_file()


def resolve_run_dir_from_checkpoint(checkpoint_path: str | os.PathLike[str]) -> Path:
    """Resolve the training run directory from either a checkpoint file or LoRA dir."""
    ckpt = Path(checkpoint_path)
    if ckpt.is_file():
        return ckpt.parents[1]
    if ckpt.is_dir():
        # <run_dir>/final_model or <run_dir>/checkpoints/steps_N_lora
        if (ckpt.parent / "config.yaml").is_file() or (ckpt.parent / "config.json").is_file():
            return ckpt.parent
        if (ckpt.parents[1] / "config.yaml").is_file() or (ckpt.parents[1] / "config.json").is_file():
            return ckpt.parents[1]
        return ckpt.parent
    raise FileNotFoundError(f"Checkpoint path `{checkpoint_path}` does not exist.")


def _extract_base_vlm_id(cfg: Any) -> str | None:
    framework_cfg = _cfg_get(cfg, "framework", None)
    qwenvl_cfg = _cfg_get(framework_cfg, "qwenvl", None)
    base_vlm = _cfg_get(qwenvl_cfg, "base_vlm", None)
    return str(base_vlm) if base_vlm is not None else None


def _save_tensor_dict(tensor_dict: dict[str, torch.Tensor], path: Path, save_format: str) -> None:
    if save_format == "safetensors":
        from safetensors.torch import save_file

        cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensor_dict.items()}
        save_file(cpu_tensors, str(path))
    elif save_format == "pt":
        cpu_tensors = {k: v.detach().cpu() for k, v in tensor_dict.items()}
        torch.save(cpu_tensors, str(path))
    else:
        raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")


def _load_tensor_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return torch.load(str(path), map_location="cpu")


def save_lora_checkpoint(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    save_dir: str | os.PathLike[str],
    cfg: Any = None,
    save_format: str = "pt",
    step: int | None = None,
) -> Path:
    """Save a self-contained joint checkpoint for VLM LoRA + non-VLM modules.

    Directory layout written to ``save_dir``::

        <save_dir>/
            vlm_adapter/                 # PEFT save_pretrained output
            non_vlm_trainable.{pt,safetensors}  # Full state for all non-VLM modules
            lora_manifest.json           # Metadata contract for reload & resume

    Passing ``state_dict`` from ``accelerator.get_state_dict(model)`` ensures
    compatibility with Accelerate / DeepSpeed ZeRO parameter gathering.
    """
    lora_cfg = get_vlm_lora_config(cfg) if cfg is not None else VlmLoraConfig(enabled=True)
    _, _, peft_module, dotted_path = resolve_vlm_target(model, target_attr=lora_cfg.target_attr)
    if not _is_peft_model(peft_module):
        raise RuntimeError(f"Cannot save adapter-only LoRA checkpoint: `{dotted_path}` is not wrapped by PEFT.")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / VLM_ADAPTER_DIRNAME

    vlm_prefix = dotted_path + "."
    vlm_sub_sd: dict[str, torch.Tensor] = {}
    non_vlm_sd: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.startswith(vlm_prefix):
            vlm_sub_sd[key[len(vlm_prefix) :]] = tensor.detach().cpu()
        else:
            non_vlm_sd[key] = tensor.detach().cpu()

    # Save PEFT adapter using the gathered VLM state_dict (ZeRO-safe).
    peft_module.save_pretrained(str(adapter_dir), state_dict=vlm_sub_sd)

    non_vlm_filename: str | None = None
    if non_vlm_sd:
        non_vlm_filename = NON_VLM_WEIGHTS_SAFETENSORS if save_format == "safetensors" else NON_VLM_WEIGHTS_PT
        _save_tensor_dict(non_vlm_sd, out_dir / non_vlm_filename, save_format=save_format)

    manifest = {
        "format_version": LORA_MANIFEST_VERSION,
        "vlm_target_attr": dotted_path,
        "base_vlm": _extract_base_vlm_id(cfg),
        "adapter_dir": VLM_ADAPTER_DIRNAME,
        "non_vlm_weights_file": non_vlm_filename,
        "num_non_vlm_tensors": len(non_vlm_sd),
        "save_format": save_format,
        "step": step,
    }
    with open(out_dir / LORA_MANIFEST_FILENAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        f"Saved joint VLM LoRA checkpoint to `{out_dir}` "
        f"(adapter=`{VLM_ADAPTER_DIRNAME}`, non_vlm_tensors={len(non_vlm_sd)})"
    )
    return out_dir


def load_lora_checkpoint(
    model: nn.Module,
    checkpoint_dir: str | os.PathLike[str],
    merge_lora: bool = False,
    is_trainable: bool = False,
) -> nn.Module:
    """Restore a joint VLM LoRA checkpoint into ``model``.

    Handles both:
      - Cold reload (``baseframework.from_pretrained``): wraps the base VLM via
        ``PeftModel.from_pretrained`` and strictly restores all non-VLM weights.
      - Warm resume (trainer ``is_resume=True`` when PEFT is already attached
        and bound to an optimizer): loads adapter weights in-place via
        ``set_peft_model_state_dict`` so optimizer parameter references remain valid.
    """
    peft = _import_peft()
    ckpt_dir = Path(checkpoint_dir)
    manifest_path = ckpt_dir / LORA_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing `{LORA_MANIFEST_FILENAME}` in LoRA checkpoint directory `{ckpt_dir}`.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    version = manifest.get("format_version")
    if version != LORA_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported LoRA checkpoint format_version={version!r} in `{manifest_path}` "
            f"(expected {LORA_MANIFEST_VERSION})."
        )

    dotted_path = manifest["vlm_target_attr"]
    adapter_dir = ckpt_dir / manifest.get("adapter_dir", VLM_ADAPTER_DIRNAME)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Missing PEFT adapter directory `{adapter_dir}`.")

    parent, attr_name, target_module, resolved_path = resolve_vlm_target(model, target_attr=dotted_path)
    if _is_peft_model(target_module):
        # Warm resume: update adapter weights in-place without replacing Parameter objects.
        adapter_weights = peft.load_peft_weights(str(adapter_dir), device="cpu")
        incompatible = peft.set_peft_model_state_dict(target_module, adapter_weights)
        unexpected = getattr(incompatible, "unexpected_keys", None) or []
        if unexpected:
            raise RuntimeError(f"Unexpected LoRA adapter keys when resuming from `{adapter_dir}`: {unexpected}")
    else:
        peft_model = peft.PeftModel.from_pretrained(
            target_module,
            str(adapter_dir),
            is_trainable=is_trainable,
        )
        setattr(parent, attr_name, peft_model)
    model._vlm_lora_target_attr = resolved_path

    # Strictly restore non-VLM weights (action_model, projectors, etc.)
    vlm_prefix = resolved_path + "."
    expected_non_vlm_keys = {k for k in model.state_dict().keys() if not k.startswith(vlm_prefix)}
    non_vlm_filename = manifest.get("non_vlm_weights_file")

    if non_vlm_filename:
        non_vlm_path = ckpt_dir / non_vlm_filename
        if not non_vlm_path.is_file():
            raise FileNotFoundError(
                f"Manifest references non-VLM weights `{non_vlm_filename}`, but `{non_vlm_path}` is missing."
            )
        non_vlm_sd = _load_tensor_dict(non_vlm_path)
    else:
        non_vlm_sd = {}

    ckpt_non_vlm_keys = set(non_vlm_sd.keys())
    missing_keys = sorted(expected_non_vlm_keys - ckpt_non_vlm_keys)
    unexpected_keys = sorted(ckpt_non_vlm_keys - expected_non_vlm_keys)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Non-VLM state_dict mismatch when loading `{ckpt_dir}`: "
            f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
        )

    if non_vlm_sd:
        model.load_state_dict(non_vlm_sd, strict=False)

    if merge_lora:
        merge_vlm_lora(model, target_attr=resolved_path)

    return model
