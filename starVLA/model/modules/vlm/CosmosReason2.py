# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Haron Wan / CUHK Shenzhen] in [2026].
# Modified by [Jiajun Fu / Tsinghua University] in [2026].
# Modification: [checkpoint-defined N1.7 initialization and configurable input formatting].

import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import transformers
from PIL import Image
from transformers.modeling_outputs import CausalLMOutputWithPast

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parents[1]
SEPARATOR = "-" * 20

PIXELS_PER_TOKEN = 32**2
"""Number of pixels per visual token."""


class _CosmosReason2_Interface(nn.Module):
    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()
        qwenvl_config = config.framework.get("qwenvl", {})
        model_name = qwenvl_config.get("base_vlm", "nvidia/Cosmos-Reason2-2B")

        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        # Native N1.7 checkpoints contain the complete truncated backbone.
        # Initialize its architecture without loading unrelated base weights.
        if qwenvl_config.get("initialize_from_config", False):
            revision = qwenvl_config.get("revision")
            config_kwargs = {"revision": revision} if revision else {}
            model_config = transformers.AutoConfig.from_pretrained(model_name, **config_kwargs)
            layers = int(qwenvl_config.get("select_layer", model_config.text_config.num_hidden_layers))
            if not 0 < layers <= model_config.text_config.num_hidden_layers:
                raise ValueError(f"Invalid Cosmos language layer count: {layers}")
            model_config.text_config.num_hidden_layers = layers
            # Build rotary frequencies in float32 before applying the checkpoint weight dtype.
            self.model = transformers.Qwen3VLForConditionalGeneration._from_config(
                model_config,
                dtype=torch.float32,
                attn_implementation=attn_implementation,
            ).to(dtype=getattr(torch, qwenvl_config.get("weight_dtype", "bfloat16")))
        else:
            self.model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
                model_name, dtype=torch.bfloat16, attn_implementation=attn_implementation
            )
        revision = qwenvl_config.get("revision")
        processor_kwargs = {"revision": revision} if revision else {}
        self.processor = transformers.Qwen3VLProcessor.from_pretrained(model_name, **processor_kwargs)
        if qwenvl_config.get("padding_side") is not None:
            self.processor.tokenizer.padding_side = qwenvl_config.padding_side
        self.config = config

        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        self.tune_llm = qwenvl_config.get("tune_llm", True)
        self.tune_visual = qwenvl_config.get("tune_visual", True)
        self.tune_top_llm_layers = int(qwenvl_config.get("tune_top_llm_layers", 0))
        if not self.tune_llm:
            self.model.language_model.requires_grad_(False)
            if self.tune_top_llm_layers:
                for layer in self.model.language_model.layers[-self.tune_top_llm_layers :]:
                    layer.requires_grad_(True)
        if not self.tune_visual:
            self.model.visual.requires_grad_(False)
        self.image_transform = None
        # Reuse shared video transforms for the checkpoint's resize/crop/resize input recipe.
        if qwenvl_config.get("image_size") is not None:
            from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
            from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata
            from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
            from starVLA.dataloader.gr00t_lerobot.transform.video import VideoCrop, VideoResize

            size = int(qwenvl_config.image_size)
            resize = dict(
                apply_to=["video.image"],
                backend="albumentations",
                height=size,
                width=size,
                interpolation="area",
            )
            self.image_transform = ComposedModalityTransform(
                transforms=[
                    VideoResize(**resize),
                    VideoCrop(
                        apply_to=["video.image"],
                        backend="albumentations",
                        height=size,
                        width=size,
                        scale=qwenvl_config.get("crop_fraction", 1.0),
                    ),
                    VideoResize(**resize),
                ]
            )
            self.image_transform.set_metadata(
                DatasetMetadata(
                    statistics={"state": {}, "action": {}},
                    modalities={
                        "state": {},
                        "action": {},
                        "video": {"image": {"resolution": (size, size), "channels": 3, "fps": 1}},
                    },
                    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                )
            )
            self.image_transform.eval()

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # Restore frozen-module modes after model.train(), keeping selected top layers trainable.
        if not self.tune_llm:
            self.model.language_model.eval()
            if self.training and self.tune_top_llm_layers:
                for layer in self.model.language_model.layers[-self.tune_top_llm_layers :]:
                    layer.train()
        if not self.tune_visual:
            self.model.visual.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )
        return outputs

    def generate(
        self,
        **kwargs,
    ):
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(
        self, images, instructions, *, add_generation_prompt=None, formalize_language=None, **kwargs
    ):
        from deployment.model_server.tools.image_tools import resize_with_pad

        qwenvl_config = self.config.framework.qwenvl
        # Checkpoints may override prompt formatting while retaining the existing Qwen processor.
        if add_generation_prompt is None:
            add_generation_prompt = qwenvl_config.get("add_generation_prompt", True)
        if formalize_language is None:
            formalize_language = qwenvl_config.get("formalize_language", False)
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions, strict=False):
            if self.image_transform is not None:
                processed = []
                for image in imgs:
                    image = np.asarray(image)
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                        raise ValueError("Cosmos image preprocessing expects uint8 HWC RGB images")
                    video = image[None]
                    # Square padding preserves aspect ratio before the configured resize/crop.
                    if qwenvl_config.get("pad_to_square", False):
                        side = max(image.shape[:2])
                        video = resize_with_pad(video, side, side)
                    video = self.image_transform({"video.image": video})["video.image"]
                    processed.append(Image.fromarray(video[0]))
                imgs = processed
            content = [{"type": "image", "image": img} for img in imgs]

            if formalize_language:
                instruction = re.sub(r"[^\w\s]", "", instruction.lower())
            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            messages.append(msg)

        # Process inputs
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            # fps=4,
        )

        return inputs.to(self.model.device)


if __name__ == "__main__":
    import argparse

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)

    cfg.framework.qwenvl.base_vlm = "playground/Pretrained_models/nvidia/Cosmos-Reason2-2B"
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    qwen_vl = _CosmosReason2_Interface(cfg)

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "assets/starvla_LIBERO.png",
                },
                {"type": "text", "text": "What is the robot most likely to do?"},
            ],
        },
    ]

    # Process inputs
    inputs = qwen_vl.processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    # Run inference
    generated_ids = qwen_vl.model.generate(**inputs, max_new_tokens=4096)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids, strict=False)
    ]
    output_text = qwen_vl.processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    print(SEPARATOR)
    print(output_text[0])
    print(SEPARATOR)

    print("Done!")
