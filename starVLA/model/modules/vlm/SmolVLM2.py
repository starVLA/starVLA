# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""
SmolVLM2 VL Interface for starVLA.

Mirrors `_MiniCPM_VL_Interface` / `_QWen3_5_VL_Interface` so existing VLM4A
frameworks can swap in SmolVLM2 checkpoints
(`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `SmolVLM2-2.2B-Instruct`, ...)
through `framework.qwenvl.base_vlm` without framework changes.

SmolVLM2 uses the Idefics3 architecture (SigLIP vision encoder + SmolLM2 text
tower with a pixel-shuffle connector) and the native Transformers
`SmolVLMForConditionalGeneration` / `AutoProcessor` path (transformers >= 4.50).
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
    from transformers import SmolVLMForConditionalGeneration
except ImportError as import_error:
    raise ImportError(
        "SmolVLM2 requires transformers >= 4.50.0 (SmolVLMForConditionalGeneration is unavailable). "
        "Please upgrade transformers or pick a different backbone."
    ) from import_error

logger = initialize_overwatch(__name__)

_MIN_TRANSFORMERS = (4, 50, 0)


def _check_transformers_version():
    import transformers

    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", transformers.__version__)
    version = tuple(int(g) for g in match.groups(default="0")) if match else (0, 0, 0)
    if version < _MIN_TRANSFORMERS:
        raise ImportError(
            f"SmolVLM2 needs transformers >= 4.50.0, found {transformers.__version__}. "
            "Please upgrade transformers or pick a different backbone."
        )


class _SmolVLM2_VL_Interface(nn.Module):
    """
    Lightweight wrapper around SmolVLM2 (Idefics3-architecture) checkpoints.

    Purpose:
        - Match the interface of `_QWen3_5_VL_Interface` exactly so framework
          files can be VLM-agnostic.
        - Centralize SmolVLM2 preprocessing (chat template + image packing,
          including the `pixel_attention_mask` that masks padded image patches).
        - Surface `model.config.hidden_size = text_config.hidden_size` so
          downstream DiT / flow-matching heads read it like they do for Qwen-VL.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()
        _check_transformers_version()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        enable_grad_ckpt = bool(qwenvl_config.get("enable_gradient_checkpointing", False))

        if attn_implementation == "flash_attention_2" and not has_flash_attn():
            print("[SmolVLM2][WARNING] flash_attn not installed, falling back to sdpa")
            attn_implementation = "sdpa"

        # bf16 on GPU; keep fp32 on CPU so the wrapper stays usable for tests.
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
        )
        processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left"

        # SmolVLM2's image processor defaults to `do_image_splitting=True` with
        # `size` up to 2048px, so a small 224x224 robot view is upscaled and
        # tiled into ~17 crops (~1088 image tokens). Robot images are low
        # resolution, so process each view as a single crop instead (64 tokens).
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
            processor.image_processor.do_image_splitting = False

        if enable_grad_ckpt:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                print("[SmolVLM2] gradient_checkpointing ENABLED (use_reentrant=False)", flush=True)
            except Exception as e:
                print(f"[SmolVLM2] failed to enable gradient_checkpointing: {e}", flush=True)

        self.model = model
        self.processor = processor
        self.config = config

        text_cfg = getattr(self.model.config, "text_config", None)
        if text_cfg is None or not hasattr(text_cfg, "hidden_size"):
            raise RuntimeError(
                f"[SmolVLM2] could not locate text_config.hidden_size on `{model_id}`. "
                "Check that the checkpoint is a SmolVLM2 multimodal checkpoint."
            )
        self.model.config.hidden_size = text_cfg.hidden_size

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        """
        Forward pass through the underlying SmolVLM2 backbone.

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
            BatchFeature on `self.model.device` with input_ids, attention_mask,
            pixel_values and pixel_attention_mask.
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
        default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        help="HF model id or local path for a SmolVLM2 checkpoint.",
    )
    parser.add_argument("--attn", type=str, default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    args = parser.parse_args()

    cfg = OmegaConf.create(
        {
            "framework": {"qwenvl": {"base_vlm": args.model_id, "attn_implementation": args.attn}},
            "datasets": {"vla_data": {}},
        }
    )

    iface = _SmolVLM2_VL_Interface(cfg)
    print(f"[SmolVLM2] hidden_size = {iface.model.config.hidden_size}")
    print(f"[SmolVLM2] num_hidden_layers (text) = {iface.model.config.text_config.num_hidden_layers}")
    print(f"[SmolVLM2] device = {next(iface.model.parameters()).device}")

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    batch = iface.build_qwenvl_inputs(
        images=[[img, img], [img, img]],
        instructions=["Pick up the red block.", "Stack the green cube on the blue cube."],
    )
    print(f"[SmolVLM2] input_ids shape = {batch['input_ids'].shape}")
    out = iface(**batch, output_hidden_states=True, return_dict=True)
    print(f"[SmolVLM2] num hidden states emitted = {len(out.hidden_states)}")
    print(f"[SmolVLM2] last hidden state shape = {tuple(out.hidden_states[-1].shape)}")
    print("[SmolVLM2] OK")
