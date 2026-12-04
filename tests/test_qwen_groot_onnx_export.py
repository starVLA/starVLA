# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""CPU unit tests for scoped two-stage QwenGR00T ONNX export and runtime parity.

Tests use authentic ``transformers.Qwen3VLForConditionalGeneration``,
``transformers.Qwen2_5_VLForConditionalGeneration`` (tiny randomly initialized configs),
and StarVLA's real ``FlowmatchingActionHead`` — no external downloads or GPU required.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

from deployment.onnx.qwen_groot import (
    ACTION_HEAD_ONNX_FILENAME,
    META_FILENAME,
    VLM_ONNX_FILENAME,
    QwenGR00TActionHeadStepWrapper,
    QwenGR00TONNXPolicy,
    compute_qwen_vl_mrope_position_ids,
    export_qwen_groot_onnx,
    verify_qwen_groot_onnx,
)
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


class _TinyRealQwenInterface(nn.Module):
    """Wraps a tiny real HF Qwen3-VL or Qwen2.5-VL model with deterministic inputs."""

    def __init__(self, variant: str = "qwen3"):
        super().__init__()
        torch.manual_seed(0)
        self.variant = variant
        if variant == "qwen3":
            cfg = Qwen3VLConfig(
                text_config={
                    "vocab_size": 256,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]},
                },
                vision_config={
                    "depth": 2,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_heads": 4,
                    "in_channels": 3,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "out_hidden_size": 64,
                    "num_position_embeddings": 64,
                    "deepstack_visual_indexes": [0],
                },
                image_token_id=10,
                video_token_id=11,
                vision_start_token_id=12,
                vision_end_token_id=13,
            )
            self.model = Qwen3VLForConditionalGeneration(cfg).eval()
            self.patch_dim = 3 * 2 * 16 * 16
        elif variant == "qwen2_5":
            cfg = Qwen2_5_VLConfig(
                text_config={
                    "vocab_size": 256,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rope_scaling": {"type": "default", "mrope_section": [2, 3, 3]},
                },
                vision_config={
                    "depth": 2,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_heads": 4,
                    "in_channels": 3,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "out_hidden_size": 64,
                    "window_size": 28,
                    "fullatt_block_indexes": [1],
                },
                image_token_id=10,
                video_token_id=11,
                vision_start_token_id=12,
                vision_end_token_id=13,
            )
            self.model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
            self.patch_dim = 3 * 2 * 14 * 14
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def build_qwenvl_inputs(self, images, instructions, **kwargs):
        # Single view [1, 4, 4] => 16 patches => 4 merged visual tokens (token id 10)
        batch_size = len(instructions)
        num_views = len(images[0])
        rows_ids = []
        rows_mask = []
        for idx, text in enumerate(instructions):
            extra = max(2, len(text.split()))
            # Include left padding on batch item 0 to exercise padding mask + mRoPE
            pad_len = 1 if idx == 0 else 0
            seq = [0] * pad_len + [1, 2]
            for _ in range(num_views):
                seq.extend([12, 10, 10, 10, 10, 13])
            seq.extend([(i % 20) + 20 for i in range(extra)])
            rows_ids.append(seq)
            rows_mask.append([0] * pad_len + [1] * (len(seq) - pad_len))

        max_len = max(len(r) for r in rows_ids)
        padded_ids = [[0] * (max_len - len(r)) + r for r in rows_ids]
        padded_mask = [[0] * (max_len - len(m)) + m for m in rows_mask]

        total_imgs = batch_size * num_views
        gen = torch.Generator().manual_seed(123)
        pixel_values = torch.randn((total_imgs * 16, self.patch_dim), generator=gen, dtype=torch.float32)
        image_grid_thw = torch.tensor([[1, 4, 4]] * total_imgs, dtype=torch.long)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


def _build_tiny_framework(variant: str = "qwen3", use_state: bool = True) -> nn.Module:
    torch.manual_seed(0)
    fw = nn.Module()
    fw.qwen_vl_interface = _TinyRealQwenInterface(variant=variant)
    hidden_size = 64
    fw.config = OmegaConf.create(
        {
            "framework": {
                "name": "QwenGR00T",
                "action_model": {
                    "action_model_type": "DiT-B",
                    "hidden_size": 64,
                    "add_pos_embed": True,
                    "max_seq_len": 64,
                    "action_dim": 7,
                    "state_dim": 7 if use_state else 0,
                    "action_horizon": 4,
                    "noise_beta_alpha": 1.5,
                    "noise_beta_beta": 1.0,
                    "noise_s": 0.999,
                    "num_timestep_buckets": 1000,
                    "num_inference_timesteps": 4,
                    "num_target_vision_tokens": 4,
                    "diffusion_model_cfg": {
                        "cross_attention_dim": hidden_size,
                        "dropout": 0.0,
                        "final_dropout": False,
                        "interleave_self_attention": True,
                        "norm_type": "ada_norm",
                        "num_layers": 2,
                        "output_dim": 64,
                        "positional_embeddings": None,
                    },
                },
            }
        }
    )
    fw.action_model = FlowmatchingActionHead(fw.config)
    fw.eval()
    return fw


@pytest.mark.parametrize("variant", ["qwen3", "qwen2_5"])
def test_numpy_mrope_matches_hf_get_rope_index(variant: str):
    iface = _TinyRealQwenInterface(variant=variant)
    qwen_inputs = iface.build_qwenvl_inputs(
        images=[[None], [None]],
        instructions=["pick up the cup", "stack the red block on the green block"],
    )
    ref_pos, _ = iface.model.model.get_rope_index(
        input_ids=qwen_inputs["input_ids"],
        image_grid_thw=qwen_inputs["image_grid_thw"],
        attention_mask=qwen_inputs["attention_mask"],
    )
    np_pos = compute_qwen_vl_mrope_position_ids(
        qwen_inputs["input_ids"].numpy(),
        qwen_inputs["attention_mask"].numpy(),
        qwen_inputs["image_grid_thw"].numpy(),
        spatial_merge_size=iface.model.config.vision_config.spatial_merge_size,
        image_token_id=iface.model.config.image_token_id,
        vision_start_token_id=iface.model.config.vision_start_token_id,
    )
    np.testing.assert_array_equal(np_pos, ref_pos.numpy())


@pytest.mark.parametrize(
    ("variant", "use_state"),
    [
        ("qwen3", False),
        ("qwen3", True),
        ("qwen2_5", True),
    ],
)
def test_qwen_groot_two_stage_onnx_export_and_ort_parity(tmp_path: Path, variant: str, use_state: bool):
    fw = _build_tiny_framework(variant=variant, use_state=use_state)
    export_dir = tmp_path / f"export_{variant}_state_{use_state}"

    export_qwen_groot_onnx(
        fw,
        output_dir=export_dir,
        image_size=(64, 64),
        num_views=1,
        use_state=use_state,
        dtype="fp32",
        opset_version=17,
        device="cpu",
    )

    assert (export_dir / VLM_ONNX_FILENAME).is_file()
    assert (export_dir / ACTION_HEAD_ONNX_FILENAME).is_file()
    assert (export_dir / META_FILENAME).is_file()

    meta = json.loads((export_dir / META_FILENAME).read_text(encoding="utf-8"))
    assert meta["framework"] == "QwenGR00T"
    assert meta["use_state"] is use_state
    assert meta["has_position_ids"] is True
    assert meta["mrope_config"] is not None
    assert meta["action_horizon"] == 4
    assert meta["action_dim"] == 7
    if use_state:
        assert "state" in meta["action_head_input_names"]
    else:
        assert "state" not in meta["action_head_input_names"]

    # Default prompt verification
    report = verify_qwen_groot_onnx(
        fw,
        export_dir,
        providers=["CPUExecutionProvider"],
        device="cpu",
    )
    assert report.vlm_max_abs_diff < 1e-4
    assert report.action_step_max_abs_diff < 1e-4
    assert report.e2e_max_abs_diff < 1e-4
    assert report.e2e_cosine_sim > 0.99999

    # Dynamic prompt length + runtime-adjustable denoising steps + pure-NumPy mRoPE
    longer_inputs = fw.qwen_vl_interface.build_qwenvl_inputs(
        images=[[None]],
        instructions=["pick up the red block from the left corner of the wooden table and place it neatly"],
    )
    state = torch.zeros((1, 1, 7), dtype=torch.float32) if use_state else None
    report_dyn = verify_qwen_groot_onnx(
        fw,
        export_dir,
        qwen_inputs=longer_inputs,
        state=state,
        providers=["CPUExecutionProvider"],
        device="cpu",
        num_inference_timesteps=6,
    )
    assert report_dyn.vlm_max_abs_diff < 1e-4
    assert report_dyn.e2e_max_abs_diff < 1e-4
    assert report_dyn.num_inference_timesteps == 6

    # Standalone policy without PyTorch model weights for position_ids computation
    policy = QwenGR00TONNXPolicy(export_dir, providers=["CPUExecutionProvider"])
    out = policy.predict_action_from_tensors(
        longer_inputs,
        state=state,
        num_inference_timesteps=6,
        init_noise=np.zeros((1, 4, 7), dtype=np.float32),
    )
    assert out["normalized_actions"].shape == (1, 4, 7)

    # Mismatched image_grid_thw must fail fast with a clear ValueError
    bad_inputs = dict(longer_inputs)
    bad_inputs["image_grid_thw"] = torch.tensor([[1, 8, 8]], dtype=torch.long)
    with pytest.raises(ValueError, match="does not match exported fixed grid"):
        policy.encode_vlm(bad_inputs)


def test_action_head_wrapper_matches_flowmatching_predict_action():
    """Running QwenGR00TActionHeadStepWrapper in an Euler loop matches FlowmatchingActionHead.predict_action."""
    fw = _build_tiny_framework(variant="qwen3", use_state=True)
    action_head = fw.action_model
    wrapper = QwenGR00TActionHeadStepWrapper(action_head, use_state=True)

    vl_embs = torch.randn(1, 10, 64)
    enc_mask = torch.ones(1, 10, dtype=torch.bool)
    state = torch.randn(1, 1, 7)

    torch.manual_seed(99)
    ref_actions = action_head.predict_action(vl_embs, state, encoder_attention_mask=enc_mask)

    torch.manual_seed(99)
    actions = torch.randn(1, action_head.action_horizon, action_head.action_dim)
    num_steps = action_head.num_inference_timesteps
    dt = 1.0 / num_steps
    with torch.no_grad():
        for step_idx in range(num_steps):
            t_disc = int((step_idx / float(num_steps)) * action_head.num_timestep_buckets)
            t_tensor = torch.full((1,), t_disc, dtype=torch.long)
            actions = actions + dt * wrapper(vl_embs, enc_mask, actions, t_tensor, state)

    torch.testing.assert_close(actions, ref_actions, rtol=1e-5, atol=1e-6)
