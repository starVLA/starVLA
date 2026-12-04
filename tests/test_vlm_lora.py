# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for opt-in VLM LoRA training, joint checkpoints, reload, and resume."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.config_tracker import wrap_config
from starVLA.training.trainer_utils.lora_utils import (
    LORA_MANIFEST_FILENAME,
    VLM_ADAPTER_DIRNAME,
    apply_vlm_lora,
    get_vlm_lora_config,
    is_lora_checkpoint_dir,
    is_vlm_lora_applied,
    load_lora_checkpoint,
    merge_vlm_lora,
    save_lora_checkpoint,
)
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups

peft = pytest.importorskip("peft")


class _TinyVLMBackbone(nn.Module):
    """Minimal backbone exposing standard projection names for PEFT LoRA tests."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return self.norm(self.o_proj(q + k + v))


class _TinyVLMInterface(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.model = _TinyVLMBackbone(dim=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _TinyActionHead(nn.Module):
    def __init__(self, dim: int = 16, action_dim: int = 7):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, action_dim)
        self.register_buffer("scale_buf", torch.ones(action_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(h))) * self.scale_buf


_TEST_FRAMEWORK_NAME = "_UnitTestTinyVlmLoraFramework"


if _TEST_FRAMEWORK_NAME not in FRAMEWORK_REGISTRY._registry:

    @FRAMEWORK_REGISTRY.register(_TEST_FRAMEWORK_NAME)
    class _TinyFramework(baseframework):
        def __init__(self, config):
            super().__init__()
            self.config = config
            torch.manual_seed(int(config.get("seed", 1234)))
            dim = int(config.framework.get("hidden_dim", 16))
            action_dim = int(config.framework.get("action_dim", 7))
            self.qwen_vl_interface = _TinyVLMInterface(dim=dim)
            self.action_model = _TinyActionHead(dim=dim, action_dim=action_dim)

        def forward(self, examples):
            x = torch.stack([ex["x"] for ex in examples], dim=0)
            target = torch.stack([ex["action"] for ex in examples], dim=0)
            pred = self.action_model(self.qwen_vl_interface(x))
            return {"action_loss": nn.functional.mse_loss(pred, target)}

        @torch.no_grad()
        def predict_action(self, examples, **kwargs):
            x = torch.stack([ex["x"] for ex in examples], dim=0)
            pred = self.action_model(self.qwen_vl_interface(x))
            return {"normalized_actions": pred.cpu().numpy()}


def _make_cfg(*, lora_enabled: bool = True, save_adapter_only: bool = True, merge_on_load: bool = False):
    return OmegaConf.create(
        {
            "seed": 1234,
            "framework": {
                "name": _TEST_FRAMEWORK_NAME,
                "hidden_dim": 16,
                "action_dim": 7,
                "qwenvl": {"base_vlm": "tiny-dummy-vlm"},
                "vlm": {
                    "lora": {
                        "enabled": lora_enabled,
                        "r": 4,
                        "lora_alpha": 8,
                        "lora_dropout": 0.0,
                        "bias": "none",
                        "target_modules": ["q_proj", "v_proj"],
                        "save_adapter_only": save_adapter_only,
                        "merge_on_load": merge_on_load,
                    }
                },
            },
            "trainer": {
                "freeze_modules": "",
                "pretrained_checkpoint": None,
                "learning_rate": {
                    "base": 1e-3,
                    "qwen_vl_interface": 2e-3,
                    "action_model": 5e-3,
                },
            },
        }
    )


def _train_steps(model: nn.Module, cfg, steps: int = 3):
    param_groups = build_param_lr_groups(model, cfg)
    optimizer = torch.optim.AdamW(param_groups, lr=1e-3)
    torch.manual_seed(7)
    batch = [{"x": torch.randn(16), "action": torch.randn(7)} for _ in range(2)]
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model(batch)["action_loss"]
        loss.backward()
        optimizer.step()
    model.eval()
    return batch


def _write_run_metadata(run_dir: Path, cfg) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    with open(run_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump({"dummy": {"action": {"mean": [0.0] * 7, "std": [1.0] * 7}}}, f)


def test_lora_disabled_is_noop():
    cfg = _make_cfg(lora_enabled=False)
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    before_keys = set(model.state_dict().keys())

    wrapped = apply_vlm_lora(model, cfg)
    assert wrapped is model
    assert not is_vlm_lora_applied(model)
    assert set(model.state_dict().keys()) == before_keys
    assert all(p.requires_grad for p in model.parameters())


def test_lora_wraps_vlm_and_excludes_frozen_base_from_optimizer():
    cfg = _make_cfg(lora_enabled=True)
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    apply_vlm_lora(model, cfg)
    # Idempotent re-application must not double-wrap.
    apply_vlm_lora(model, cfg)
    assert is_vlm_lora_applied(model)

    vlm_trainable = [n for n, p in model.qwen_vl_interface.named_parameters() if p.requires_grad]
    vlm_frozen = [n for n, p in model.qwen_vl_interface.named_parameters() if not p.requires_grad]
    assert vlm_trainable and all("lora_" in n for n in vlm_trainable)
    assert vlm_frozen and all("lora_" not in n for n in vlm_frozen)
    assert all(p.requires_grad for p in model.action_model.parameters())

    param_groups = build_param_lr_groups(model, cfg)
    opt_param_ids = {id(p) for g in param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert id(p) in opt_param_ids, f"Trainable param `{name}` missing from optimizer"
        else:
            assert id(p) not in opt_param_ids, f"Frozen param `{name}` leaked into optimizer"

    group_by_name = {g["name"]: g for g in param_groups}
    assert group_by_name["qwen_vl_interface"]["lr"] == pytest.approx(2e-3)
    assert group_by_name["action_model"]["lr"] == pytest.approx(5e-3)


@pytest.mark.parametrize("save_format", ["pt", "safetensors"])
def test_joint_adapter_only_save_reload_and_merge_parity(tmp_path: Path, save_format: str):
    cfg = _make_cfg(lora_enabled=True, save_adapter_only=True)
    tracked_cfg = wrap_config(cfg)
    _ = tracked_cfg.framework.name
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](tracked_cfg)
    apply_vlm_lora(model, tracked_cfg)
    assert get_vlm_lora_config(tracked_cfg).enabled

    batch = _train_steps(model, tracked_cfg, steps=4)
    ref_out = model.predict_action(batch)["normalized_actions"]

    run_dir = tmp_path / "run_adapter_only"
    ckpt_dir = run_dir / "checkpoints" / "steps_4_lora"
    tracked_cfg.save_accessed_config(run_dir / "config.yaml", use_original_values=False)
    with open(run_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump({"dummy": {}}, f)

    save_lora_checkpoint(
        model=model,
        state_dict=model.state_dict(),
        save_dir=ckpt_dir,
        cfg=tracked_cfg,
        save_format=save_format,
        step=4,
    )

    assert is_lora_checkpoint_dir(ckpt_dir)
    assert (ckpt_dir / LORA_MANIFEST_FILENAME).is_file()
    assert (ckpt_dir / VLM_ADAPTER_DIRNAME).is_dir()

    # Reload without merging
    reloaded = baseframework.from_pretrained(str(ckpt_dir), merge_lora=False)
    reloaded.eval()
    assert is_vlm_lora_applied(reloaded)
    reloaded_out = reloaded.predict_action(batch)["normalized_actions"]
    np.testing.assert_allclose(reloaded_out, ref_out, rtol=1e-5, atol=1e-5)

    # Reload with merge_lora=True (zero-overhead inference)
    merged = baseframework.from_pretrained(str(ckpt_dir), merge_lora=True)
    merged.eval()
    assert not is_vlm_lora_applied(merged)
    merged_out = merged.predict_action(batch)["normalized_actions"]
    np.testing.assert_allclose(merged_out, ref_out, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("save_format", ["pt", "safetensors"])
def test_full_state_dict_save_and_reload_with_lora(tmp_path: Path, save_format: str):
    cfg = _make_cfg(lora_enabled=True, save_adapter_only=False)
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    apply_vlm_lora(model, cfg)
    batch = _train_steps(model, cfg, steps=3)
    ref_out = model.predict_action(batch)["normalized_actions"]

    run_dir = tmp_path / "run_full"
    _write_run_metadata(run_dir, cfg)
    ckpt_root = run_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    if save_format == "safetensors":
        from safetensors.torch import save_file

        ckpt_file = ckpt_root / "steps_3_model.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_file))
    else:
        ckpt_file = ckpt_root / "steps_3_pytorch_model.pt"
        torch.save(model.state_dict(), ckpt_file)

    reloaded = baseframework.from_pretrained(str(ckpt_file), merge_lora=False)
    reloaded.eval()
    np.testing.assert_allclose(reloaded.predict_action(batch)["normalized_actions"], ref_out, rtol=1e-5, atol=1e-5)

    merge_vlm_lora(reloaded)
    assert not is_vlm_lora_applied(reloaded)
    np.testing.assert_allclose(reloaded.predict_action(batch)["normalized_actions"], ref_out, rtol=1e-5, atol=1e-5)


def test_warm_resume_preserves_optimizer_param_references(tmp_path: Path):
    cfg = _make_cfg(lora_enabled=True, save_adapter_only=True)
    model_a = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    apply_vlm_lora(model_a, cfg)
    batch = _train_steps(model_a, cfg, steps=5)
    expected_before_resume = model_a.predict_action(batch)["normalized_actions"]

    ckpt_root = tmp_path / "checkpoints"
    save_lora_checkpoint(model_a, model_a.state_dict(), ckpt_root / "steps_2_lora", cfg=cfg, step=2)
    save_lora_checkpoint(model_a, model_a.state_dict(), ckpt_root / "steps_5_lora", cfg=cfg, step=5)

    # _get_latest_checkpoint must discover steps_5_lora
    dummy_trainer = TrainerUtils()
    dummy_trainer.accelerator = SimpleNamespace(print=lambda *a, **kw: None)
    latest_path, latest_step = dummy_trainer._get_latest_checkpoint(str(ckpt_root))
    assert latest_step == 5
    assert Path(latest_path).name == "steps_5_lora"

    # Build fresh model + LoRA + optimizer BEFORE loading checkpoint (mirrors train_starvla.py)
    model_b = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    apply_vlm_lora(model_b, cfg)
    param_groups = build_param_lr_groups(model_b, cfg)
    optimizer = torch.optim.AdamW(param_groups, lr=1e-2)
    pre_resume_param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}

    TrainerUtils.load_pretrained_backbones(model_b, latest_path)
    model_b.eval()

    # Exact parity after resume
    resumed_out = model_b.predict_action(batch)["normalized_actions"]
    np.testing.assert_allclose(resumed_out, expected_before_resume, rtol=1e-5, atol=1e-5)

    # Optimizer still points at live parameters of model_b
    live_trainable_ids = {id(p) for p in model_b.parameters() if p.requires_grad}
    assert live_trainable_ids == pre_resume_param_ids

    # Taking an optimizer step updates both LoRA weights and action_model weights
    before_lora = {n: p.detach().clone() for n, p in model_b.qwen_vl_interface.named_parameters() if p.requires_grad}
    before_head = {n: p.detach().clone() for n, p in model_b.action_model.named_parameters() if p.requires_grad}
    model_b.train()
    optimizer.zero_grad()
    model_b(batch)["action_loss"].backward()
    optimizer.step()

    assert any(
        not torch.equal(p, before_lora[n]) for n, p in model_b.qwen_vl_interface.named_parameters() if p.requires_grad
    )
    assert any(not torch.equal(p, before_head[n]) for n, p in model_b.action_model.named_parameters() if p.requires_grad)


def test_missing_non_vlm_weights_raises_strict_error(tmp_path: Path):
    cfg = _make_cfg(lora_enabled=True, save_adapter_only=True)
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    apply_vlm_lora(model, cfg)

    ckpt_dir = tmp_path / "broken_lora_ckpt"
    save_lora_checkpoint(model, model.state_dict(), ckpt_dir, cfg=cfg, save_format="pt", step=1)

    # Corrupt non_vlm_trainable.pt by dropping an action_model key
    non_vlm_path = ckpt_dir / "non_vlm_trainable.pt"
    sd = torch.load(non_vlm_path, map_location="cpu")
    sd.pop(next(iter(sd.keys())))
    torch.save(sd, non_vlm_path)

    fresh = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    with pytest.raises(RuntimeError, match="Non-VLM state_dict mismatch"):
        load_lora_checkpoint(fresh, ckpt_dir)


def test_lora_rejects_conflicting_freeze_modules():
    cfg = _make_cfg(lora_enabled=True)
    cfg.trainer.freeze_modules = "qwen_vl_interface"
    model = FRAMEWORK_REGISTRY[_TEST_FRAMEWORK_NAME](cfg)
    with pytest.raises(ValueError, match="Conflicting config"):
        apply_vlm_lora(model, cfg)
