# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast

from starVLA.model.tools import has_flash_attn  # unified flash-attn detection (GPU / NPU)
from starVLA.training.trainer_utils import initialize_overwatch

try:
    from transformers import Qwen3VLMoeForConditionalGeneration
except ImportError as _import_err:  # pragma: no cover
    Qwen3VLMoeForConditionalGeneration = None
    _QWEN3_MOE_IMPORT_ERROR = _import_err
else:
    _QWEN3_MOE_IMPORT_ERROR = None

logger = initialize_overwatch(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_ACTION_TOKEN_MIN = 151669  # how can we know this range? check how you add fast tokens into VLM
_ACTION_TOKEN_MAX = (
    153716  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
)


def _patch_deepspeed_topkgating_for_qwen_topk() -> None:
    import deepspeed.moe.sharded_moe as ds_moe

    if getattr(ds_moe.topkgating, "_qwen_topk_no_drop_fixed", False):
        return

    def _fixed_topkgating(
        logits: torch.Tensor,
        k: int,
        capacity_factor: float,
        min_capacity: int,
        drop_tokens: bool = True,
        ep_group=None,
        drop_policy: str = "probs",
    ):
        top_gate, top_idx = torch.topk(logits, k=k, dim=1)
        gates = F.softmax(logits, dim=1)
        num_experts = int(gates.shape[1])
        topk_masked_gates = torch.zeros_like(logits).scatter(1, top_idx, top_gate)
        mask = torch.zeros_like(gates, dtype=torch.bool).scatter_(1, top_idx, 1)
        exp_counts = torch.sum(mask, dim=0).detach().to(logits.device)
        me = torch.mean(gates, dim=0)
        ce = torch.mean(mask.float(), dim=0)
        l_aux = torch.mean(me * ce) * num_experts * num_experts / k

        if drop_tokens:
            capacity = ds_moe._capacity(gates, torch.tensor(capacity_factor * k), torch.tensor(min_capacity))
            if drop_policy == "probs":
                _, capacity_indices = torch.topk(topk_masked_gates, k=capacity, dim=0, sorted=False)
                capacity_mask = torch.zeros_like(logits).scatter(0, capacity_indices, 1)
                mask = torch.logical_and(mask, capacity_mask)
                locations = torch.cumsum(mask, dim=0) - 1
            elif drop_policy == "position":
                locations = torch.cumsum(mask, dim=0) - 1
                mask *= torch.lt(locations, capacity)
            else:
                raise ValueError(f"Invalid drop_policy: {drop_policy}")
        else:
            locations = torch.cumsum(mask, dim=0) - 1
            new_capacity = torch.max(exp_counts)
            if ep_group is not None:
                dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=ep_group)
            if ds_moe.groups._get_expert_model_parallel_world_size() == 1:
                tp = (
                    1
                    if ds_moe.groups.mpu is None
                    else ds_moe.bwc_tensor_model_parallel_world_size(mpu=ds_moe.groups.mpu)
                )
                new_capacity = torch.ceil(new_capacity / tp).mul(tp).to(new_capacity.dtype)
            capacity = new_capacity

        gates_masked = gates * mask
        gates_s = torch.sum(gates_masked, dim=-1, keepdim=True)
        denom_s = torch.clamp(gates_s, min=torch.finfo(gates_masked.dtype).eps)
        gates_masked = gates_masked / denom_s
        locations_sc = ds_moe._one_hot_to_float((locations * mask), capacity)
        combine_weights = torch.einsum("se,sec->sec", gates_masked, locations_sc)
        dispatch_mask = combine_weights.bool()
        return l_aux, combine_weights, dispatch_mask, exp_counts

    _fixed_topkgating._qwen_topk_no_drop_fixed = True
    ds_moe.topkgating = _fixed_topkgating


class _Qwen3VLMoeDeepSpeedExpert(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, hidden_act: str) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * expert_dim, bias=False)
        self.down_proj = nn.Linear(expert_dim, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(up * self.act_fn(gate))


class _Qwen3VLMoeDeepSpeedBlock(nn.Module):
    def __init__(self, original_mlp: nn.Module, text_config, ep_size: int) -> None:
        super().__init__()
        from deepspeed.moe.layer import MoE

        _patch_deepspeed_topkgating_for_qwen_topk()

        self.hidden_size = int(text_config.hidden_size)
        self.num_experts = int(text_config.num_experts)
        self.top_k = int(text_config.num_experts_per_tok)
        self.ep_size = int(ep_size)
        if self.num_experts % self.ep_size != 0:
            raise ValueError(f"num_experts={self.num_experts} must be divisible by moe_ep_size={self.ep_size}")
        self.num_local_experts = self.num_experts // self.ep_size

        template = _Qwen3VLMoeDeepSpeedExpert(
            hidden_size=self.hidden_size,
            expert_dim=int(text_config.moe_intermediate_size),
            hidden_act=text_config.hidden_act,
        )
        self.moe = MoE(
            hidden_size=self.hidden_size,
            expert=template,
            num_experts=self.num_experts,
            ep_size=self.ep_size,
            k=self.top_k,
            capacity_factor=1.0,
            eval_capacity_factor=1.0,
            min_capacity=1,
            drop_tokens=False,
            use_rts=True,
            use_tutel=False,
        )
        self._load_qwen_weights(original_mlp)

    def _ep_rank(self) -> int:
        if not dist.is_available() or not dist.is_initialized():
            return 0
        return dist.get_rank() % self.ep_size

    def _load_qwen_weights(self, original_mlp: nn.Module) -> None:
        ep_rank = self._ep_rank()
        expert_start = ep_rank * self.num_local_experts
        local_experts = self.moe.deepspeed_moe.experts.deepspeed_experts
        with torch.no_grad():
            self.moe.deepspeed_moe.gate.wg.weight.copy_(original_mlp.gate.weight)
            for local_idx, expert in enumerate(local_experts):
                global_idx = expert_start + local_idx
                expert.gate_up_proj.weight.copy_(original_mlp.experts.gate_up_proj[global_idx].transpose(0, 1))
                expert.down_proj.weight.copy_(original_mlp.experts.down_proj[global_idx].transpose(0, 1))

    def forward(self, hidden_states: torch.Tensor):
        output, _aux_loss, _exp_counts = self.moe(hidden_states)
        return output, None


def _enable_qwen3_vl_moe_deepspeed_ep(model: nn.Module, base_config, ep_size: int) -> None:
    if ep_size <= 1:
        return
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("framework.qwenvl.moe_ep_size > 1 requires torch.distributed to be initialized")
    if getattr(base_config, "model_type", "") != "qwen3_vl_moe":
        raise ValueError("framework.qwenvl.moe_ep_size is only valid for Qwen3-VL MoE checkpoints")

    text_config = getattr(base_config, "text_config", None)
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(language_model, "layers", None)
    if text_config is None or layers is None:
        raise RuntimeError("Unable to locate Qwen3-VL-MoE text layers for DeepSpeed MoE EP")

    replaced = 0
    for layer in layers:
        original_mlp = getattr(layer, "mlp", None)
        experts = getattr(original_mlp, "experts", None)
        if experts is None or not hasattr(experts, "gate_up_proj") or not hasattr(experts, "down_proj"):
            continue
        layer.mlp = _Qwen3VLMoeDeepSpeedBlock(original_mlp, text_config, ep_size)
        replaced += 1

    if replaced == 0:
        raise RuntimeError("No Qwen3-VL-MoE sparse MLP layers were replaced")
    model.config.text_config.moe_ep_size = ep_size
    if dist.get_rank() == 0:
        print(
            f"[QWen3] DeepSpeed MoE EP enabled: ep_size={ep_size}, replaced_layers={replaced}, "
            f"num_experts={text_config.num_experts}, top_k={text_config.num_experts_per_tok}",
            flush=True,
        )


class _QWen3_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3-VL (Qwen3VLForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct

        """
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        attn_implementation = "sdpa"
        # Fallback to sdpa if flash_attention_2 is requested but flash_attn is not installed
        if attn_implementation == "flash_attention_2":
            if not has_flash_attn():
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"

        # Pick dense vs MoE class from the base model config. Qwen3-VL-30B-A3B
        # (and other *-A*B MoE variants) report model_type == "qwen3_vl_moe";
        # loading them with the dense Qwen3VLForConditionalGeneration silently
        # drops the MoE expert weights and randomly re-initializes the MLP layers.
        _base_cfg = AutoConfig.from_pretrained(model_id)
        if getattr(_base_cfg, "model_type", "") == "qwen3_vl_moe":
            if Qwen3VLMoeForConditionalGeneration is None:
                raise ImportError(
                    "Qwen3VLMoeForConditionalGeneration is not available in the installed `transformers` version. "
                    f"Original import error: {_QWEN3_MOE_IMPORT_ERROR}"
                )
            _vlm_cls = Qwen3VLMoeForConditionalGeneration
        else:
            _vlm_cls = Qwen3VLForConditionalGeneration
        model = _vlm_cls.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,  # allow tokenizer or embedding resize compatibility
        )
        moe_ep_size = int(qwenvl_config.get("moe_ep_size", 1) or 1)
        if moe_ep_size > 1:
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                _enable_qwen3_vl_moe_deepspeed_ep(model, _base_cfg, moe_ep_size)
            else:
                print(
                    f"[QWen3] moe_ep_size={moe_ep_size} requested but distributed is not initialized; "
                    "using materialized HF MoE weights for single-process inference.",
                    flush=True,
                )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor
        self.config = config

        enable_grad_ckpt = bool(getattr(getattr(config, "trainer", object()), "gradient_checkpointing", False)) or bool(
            qwenvl_config.get("enable_gradient_checkpointing", False)
        )
        if enable_grad_ckpt:
            try:
                self.model.config.use_cache = False
                if hasattr(self.model, "gradient_checkpointing_enable"):
                    self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
                    self.model.model.language_model.gradient_checkpointing = True
                print("[QWen3] gradient_checkpointing ENABLED (use_reentrant=False)", flush=True)
            except Exception as e:
                print(f"[QWen3] failed to enable gradient_checkpointing: {e}", flush=True)

        # alin qwen3 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # only for fast base model
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen3-VL backbone.
        """

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    def forward_last_hidden_state(self, **kwargs) -> torch.Tensor:
        """
        Run the base multimodal backbone directly and return only the final hidden state.

        Skips the causal-LM vocabulary head and all-layer hidden-state retention,
        reducing memory overhead for action-token regression (e.g., QwenOFT).
        """
        base_model = getattr(self.model, "model", None)
        if base_model is None:
            outputs = self.forward(**kwargs, output_attentions=False, output_hidden_states=True, return_dict=True)
            return outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = base_model(
                **kwargs,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
                use_cache=False,
            )
        return outputs.last_hidden_state

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follow Oficial Qwen3-VL Instruct format: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
        """

        # Create messages: one message per sample
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions):
            content = [{"type": "image", "image": img} for img in imgs]

            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # Preparation for inference

        batch_inputs = self.processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )

        # if solutions, mask out the solution tokens in labels
        if solutions is not None:  #  here only for fast_tokenizer now.
            action_token_min = _ACTION_TOKEN_MIN  # how can we know this range? --> we has other way for this, but is slower see qwenhelix branch
            action_token_max = _ACTION_TOKEN_MAX  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
            labels = batch_inputs["input_ids"].clone()
            # For each sequence in the batch, find the first occurrence of an action token.
            for i in range(labels.size(0)):
                seq = labels[i]
                # Create a mask for tokens within the action token range.
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # Mask out all tokens before the first action token.
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # If no action token is found, mask the entire sequence.
                    seq[:] = IGNORE_INDEX
                    RuntimeWarning(
                        "action token are on in yout tokenizer, plz see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md."
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100  ## mask out pad tokens as well
            batch_inputs["labels"] = labels

        return batch_inputs.to(self.model.device)


if __name__ == "__main__":
    import argparse
    import os

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)

    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"
    qwen_vl = _QWen3_VL_Interface(cfg)
    pass
