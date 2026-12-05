# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Modified by [Jiajun Fu / Tsinghua University] in [2026].
# Modification: extend CosmosGR00T inputs for the GR00T N1.7 action head.
"""
CosmosGR00T Framework — Cosmos-Reason2 VLM variant of GR00T.

Identical architecture to QwenGR00T (flow-matching DiT action head),
but uses Cosmos-Reason2 as the VLM backbone. Cosmos-Reason2 is built
on the Qwen3-VL architecture with physical-reasoning pretraining,
so it shares the same interface as other Qwen VLMs.
"""

import sys
from contextlib import nullcontext
from pathlib import Path

_workspace_root = Path(__file__).parent.parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead, get_action_model
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images


@dataclass
class CosmosGR00TDefaultConfig:
    """CosmosGR00T default parameters.

    Same structure as QwenGR00T but with world_model config section.
    """

    name: str = "CosmosGR00T"
    # Action-head autocast; None skips this local context.
    head_autocast_dtype: Optional[str] = "float32"

    # === World Model backbone (Cosmos-Reason2) ===
    # Uses qwenvl key for backward compatibility with the shared interface
    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "./playground/Pretrained_models/nvidia/Cosmos-Reason2-2B",
            "attn_implementation": "sdpa",
            "vl_hidden_dim": 2048,
        }
    )

    # === Action head (Flow-matching / DiT diffusion) ===
    action_model: dict = field(
        default_factory=lambda: {
            # Select category-specific encoders using max_num_embodiments and embodiment_id.
            "use_multi_embodiment": False,
            "action_model_type": "DiT-B",
            "action_hidden_dim": 1024,
            "hidden_size": 1024,
            "add_pos_embed": True,
            "max_seq_len": 1024,
            "action_dim": 7,
            "state_dim": 7,
            "future_action_window_size": 7,
            "action_horizon": 8,
            "past_action_window_size": 0,
            "repeated_diffusion_steps": 8,
            "noise_beta_alpha": 1.5,
            "noise_beta_beta": 1.0,
            "noise_s": 0.999,
            "num_timestep_buckets": 1000,
            "num_inference_timesteps": 4,
            "num_target_vision_tokens": 32,
            "diffusion_model_cfg": {
                "cross_attention_dim": 2048,
                "dropout": 0.2,
                "final_dropout": True,
                "interleave_self_attention": True,
                "norm_type": "ada_norm",
                "num_layers": 16,
                "output_dim": 1024,
                "positional_embeddings": None,
            },
        }
    )


@FRAMEWORK_REGISTRY.register("CosmosGR00T")
class Cosmos_GR00T(baseframework):
    """
    World-Model-for-Action framework (GR00T variant).

    Components:
      - Cosmos-Reason2 world model backbone (Qwen3-VL architecture)
      - Flow-matching (DiT) diffusion head for continuous action prediction

    The world model provides richer physical-reasoning representations
    compared to a standard VLM, while keeping the same hidden_states
    interface for downstream action prediction.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(CosmosGR00TDefaultConfig, config)

        self.qwen_vl_interface = get_vlm_model(config=self.config)

        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = (
            self.qwen_vl_interface.model.config.hidden_size
        )

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)
        # Optional checkpoint weight precision, independent of autocast.
        weight_dtype = self.config.framework.action_model.get("weight_dtype")
        if weight_dtype is not None:
            self.action_model.to(dtype=getattr(torch, weight_dtype))

        # `action_horizon` is the single source of truth for chunk length.
        # Legacy aliases (`future_action_window_size`, `past_action_window_size`)
        # are normalised upstream by `share_tools.apply_config_compat`, so we
        # only ever read `action_horizon` here.
        self.action_horizon = int(self.config.framework.action_model.action_horizon)
        self.action_dim = int(self.action_model.action_dim)
        self.state_dim = int(self.config.framework.action_model.get("state_dim", 0) or 0)
        # data_* describes unpadded dataset shapes; the head may use larger fixed shapes.
        self.data_action_horizon = int(
            self.config.framework.action_model.get("data_action_horizon", self.action_horizon)
        )
        self.data_action_dim = int(self.config.framework.action_model.get("data_action_dim", self.action_dim))
        self.data_state_dim = int(self.config.framework.action_model.get("data_state_dim", self.state_dim))
        self.embodiment_id = self.config.framework.action_model.get("embodiment_id")
        dtype = self.config.framework.head_autocast_dtype
        self.head_autocast_dtype = getattr(torch, dtype) if dtype is not None else None

    def forward(self, examples: List[dict] = None, **kwargs) -> Tuple:
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]

        state = [example["state"] for example in examples] if "state" in examples[0] else None

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        backbone_attention_mask = qwen_inputs.get("attention_mask", None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        # Follow the current head dtype, including casts performed after loading.
        if self.config.framework.action_model.get("weight_dtype") is not None:
            last_hidden = last_hidden.to(dtype=next(self.action_model.parameters()).dtype)
        head_context = (
            torch.autocast("cuda", dtype=self.head_autocast_dtype) if self.head_autocast_dtype else nullcontext()
        )
        with head_context:
            actions = torch.tensor(np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype)
            actions_target = actions[:, -self.action_horizon :, :]

            repeated_diffusion_steps = (
                self.config.framework.action_model.get("repeated_diffusion_steps", 4)
                if self.config and hasattr(self.config, "framework")
                else 4
            )
            head_kwargs = {}
            if self.embodiment_id is not None:
                head_kwargs["embodiment_id"] = torch.full(
                    (len(examples) * repeated_diffusion_steps,),
                    self.embodiment_id,
                    device=last_hidden.device,
                    dtype=torch.int32,
                )
            # Pad to the head shape and exclude the padded entries from the loss.
            if any(key in self.config.framework.action_model for key in ("data_action_dim", "data_action_horizon")):
                padding = (
                    0,
                    self.action_dim - actions_target.shape[-1],
                    0,
                    self.action_horizon - actions_target.shape[1],
                )
                head_kwargs["action_mask"] = torch.nn.functional.pad(torch.ones_like(actions_target), padding).repeat(
                    repeated_diffusion_steps, 1, 1
                )
                actions_target = torch.nn.functional.pad(actions_target, padding)
            # Separate image tokens for alternating image/non-image cross-attention.
            if self.action_model.model.config.use_alternate_vl_dit:
                head_kwargs["image_mask"] = (
                    qwen_inputs["input_ids"] == self.qwen_vl_interface.model.config.image_token_id
                ).repeat(repeated_diffusion_steps, 1)

            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
            if backbone_attention_mask is not None:
                backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                    dtype=torch.bool
                )

            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=last_hidden.device, dtype=last_hidden.dtype)
                # Restore the history axis before padding each state vector.
                if "data_state_dim" in self.config.framework.action_model:
                    state = state.reshape(len(examples), -1, self.data_state_dim)
                    state = torch.nn.functional.pad(state, (0, self.state_dim - state.shape[-1]))
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(
                last_hidden_repeated,
                actions_target_repeated,
                state_repeated,
                encoder_attention_mask=backbone_attention_mask,
                **head_kwargs,
            )

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> np.ndarray:
        if type(examples) is not list:
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        backbone_attention_mask = qwen_inputs.get("attention_mask", None)
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(dtype=torch.bool)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        if self.config.framework.action_model.get("weight_dtype") is not None:
            last_hidden = last_hidden.to(dtype=next(self.action_model.parameters()).dtype)
        state = (
            torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype)
            if state is not None
            else None
        )

        head_context = (
            torch.autocast("cuda", dtype=self.head_autocast_dtype) if self.head_autocast_dtype else nullcontext()
        )
        head_kwargs = {}
        if self.embodiment_id is not None:
            head_kwargs["embodiment_id"] = torch.full(
                (len(examples),), self.embodiment_id, device=last_hidden.device, dtype=torch.int32
            )
        if state is not None and "data_state_dim" in self.config.framework.action_model:
            state = state.reshape(len(examples), -1, self.data_state_dim)
            state = torch.nn.functional.pad(state, (0, self.state_dim - state.shape[-1]))
        if self.action_model.model.config.use_alternate_vl_dit:
            head_kwargs["image_mask"] = qwen_inputs["input_ids"] == self.qwen_vl_interface.model.config.image_token_id
        with head_context:
            pred_actions = self.action_model.predict_action(
                last_hidden, state, encoder_attention_mask=backbone_attention_mask, **head_kwargs
            )

        # Remove head padding; the shared policy processor still handles action unnormalization.
        if any(key in self.config.framework.action_model for key in ("data_action_dim", "data_action_horizon")):
            pred_actions = pred_actions[:, : self.data_action_horizon, : self.data_action_dim]
        # NumPy does not support bfloat16 arrays.
        if pred_actions.dtype == torch.bfloat16:
            pred_actions = pred_actions.float()
        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}
