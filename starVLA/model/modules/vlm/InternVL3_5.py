# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""
InternVL3.5 VL Interface for starVLA.

Mirrors `_MiniCPM_VL_Interface` / `_QWen3_5_VL_Interface` so existing VLM4A
frameworks can swap in the HF-format InternVL3.5 checkpoints
(`OpenGVLab/InternVL3_5-1B-HF`, `-2B-HF`, `-4B-HF`, ...) through
`framework.qwenvl.base_vlm` without framework changes.

InternVL3.5 pairs an InternViT vision encoder with a Qwen2.5 / Qwen3 text tower
and uses the native Transformers `InternVLForConditionalGeneration` /
`AutoProcessor` path (HF-format checkpoints require transformers >= 4.52.1).
"""

import re
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

from starVLA.model.tools import has_flash_attn
from starVLA.training.trainer_utils import initialize_overwatch

try:
    from transformers import InternVLForConditionalGeneration
except ImportError as import_error:
    raise ImportError(
        "InternVL3.5 (HF format) requires transformers >= 4.52.1 "
        "(InternVLForConditionalGeneration is unavailable). "
        "Please upgrade transformers or pick a different backbone."
    ) from import_error

logger = initialize_overwatch(__name__)

_MIN_TRANSFORMERS = (4, 52, 1)


def _check_transformers_version():
    import transformers

    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", transformers.__version__)
    version = tuple(int(g) for g in match.groups(default="0")) if match else (0, 0, 0)
    if version < _MIN_TRANSFORMERS:
        raise ImportError(
            f"InternVL3.5 HF-format checkpoints need transformers >= 4.52.1, found {transformers.__version__}. "
            "Please upgrade transformers or pick a different backbone."
        )


class _InternVL3_5_VL_Interface(nn.Module):
    """
    Lightweight wrapper around HF-format InternVL3.5 checkpoints.

    Purpose:
        - Match the interface of `_QWen3_5_VL_Interface` exactly so framework
          files can be VLM-agnostic.
        - Centralize InternVL preprocessing (chat template + dynamic tiling).
        - Surface `model.config.hidden_size = text_config.hidden_size` so
          downstream DiT / flow-matching heads read it like they do for Qwen-VL.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()
        _check_transformers_version()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "OpenGVLab/InternVL3_5-1B-HF")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        enable_grad_ckpt = bool(qwenvl_config.get("enable_gradient_checkpointing", False))

        if attn_implementation == "flash_attention_2" and not has_flash_attn():
            print("[InternVL3.5][WARNING] flash_attn not installed, falling back to sdpa")
            attn_implementation = "sdpa"

        # bf16 on GPU; keep fp32 on CPU so the wrapper stays usable for tests.
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = InternVLForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
        )
        processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left"

        if enable_grad_ckpt:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                print("[InternVL3.5] gradient_checkpointing ENABLED (use_reentrant=False)", flush=True)
            except Exception as e:
                print(f"[InternVL3.5] failed to enable gradient_checkpointing: {e}", flush=True)

        self.model = model
        self.processor = processor
        self.config = config

        text_cfg = getattr(self.model.config, "text_config", None)
        if text_cfg is None or not hasattr(text_cfg, "hidden_size"):
            raise RuntimeError(
                f"[InternVL3.5] could not locate text_config.hidden_size on `{model_id}`. "
                "Check that the checkpoint is an HF-format InternVL3.5 checkpoint (`...-HF`)."
            )
        self.model.config.hidden_size = text_cfg.hidden_size

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        """
        Forward pass through the underlying InternVL3.5 backbone.

        Action / flow-matching heads consume only `hidden_states`, so we cap
        `logits_to_keep=1` by default to avoid materializing a large
        (B, L, vocab) tensor, retrying without it on older implementations.
        """
        kwargs.setdefault("logits_to_keep", 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            try:
                outputs = self.model(**kwargs)
            except TypeError as e:
                if "logits_to_keep" not in str(e):
                    raise
                kwargs.pop("logits_to_keep", None)
                outputs = self.model(**kwargs)
        return outputs

    def generate(self, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model.generate(**kwargs)

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        """
        Build a model-ready batch from raw (images, instructions). Same name and
        signature as `_QWen3_5_VL_Interface.build_qwenvl_inputs`.

        Args:
            images:       list[list[PIL.Image]] — multi-view images per sample.
            instructions: list[str]            — one instruction per sample.
            solutions:    optional list[str]   — assistant turn for SFT-style training.

        Returns:
            BatchFeature on `self.model.device` with input_ids, attention_mask
            and pixel_values (flattened dynamic-tile patches).
        """
        assert len(images) == len(instructions), "images and instructions must batch-align"

        messages = []
        for imgs, instruction in zip(images, instructions, strict=False):
            content = [{"type": "image", "image": img} for img in imgs]

            if "CoT_prompt" in self.config.datasets.vla_data:
                cot_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = cot_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solutions[len(messages)]}]})
            messages.append(msg)

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=(solutions is None),
            return_dict=True,
            return_tensors="pt",
        )
        return batch_inputs.to(self.model.device)


if __name__ == "__main__":
    import argparse

    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="OpenGVLab/InternVL3_5-1B-HF",
        help="HF model id or local path for an HF-format InternVL3.5 checkpoint.",
    )
    parser.add_argument("--attn", type=str, default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    args = parser.parse_args()

    cfg = OmegaConf.create(
        {
            "framework": {"qwenvl": {"base_vlm": args.model_id, "attn_implementation": args.attn}},
            "datasets": {"vla_data": {}},
        }
    )

    iface = _InternVL3_5_VL_Interface(cfg)
    print(f"[InternVL3.5] hidden_size = {iface.model.config.hidden_size}")
    print(f"[InternVL3.5] num_hidden_layers (text) = {iface.model.config.text_config.num_hidden_layers}")
    print(f"[InternVL3.5] device = {next(iface.model.parameters()).device}")

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    batch = iface.build_qwenvl_inputs(
        images=[[img, img], [img, img]],
        instructions=["Pick up the red block.", "Stack the green cube on the blue cube."],
    )
    print(f"[InternVL3.5] input_ids shape = {batch['input_ids'].shape}")
    out = iface(**batch, output_hidden_states=True, return_dict=True)
    print(f"[InternVL3.5] num hidden states emitted = {len(out.hidden_states)}")
    print(f"[InternVL3.5] last hidden state shape = {tuple(out.hidden_states[-1].shape)}")
    print("[InternVL3.5] OK")
