"""Expose Qwen4 token log probabilities to verl's standard FSDP2 SFT engine."""

from contextlib import nullcontext
from types import MethodType

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from transformers import AutoModelForImageTextToText
from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
from verl.models.transformers.dense_common import CausalLMOutputForPPO
from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

from .sparse_qsa import enable_sparse_training


def project(self, hidden_states, targets=None, temperature=1.0):
    if targets is None:
        return nn.functional.linear(hidden_states, self.weight, self.bias)
    return linear_cross_entropy(hidden_states, self.weight, targets, temperature, "none")


def lookup(self, indices):
    if isinstance(self, FSDPModule):
        # Embedding gradients use the indices and table shape, not the table values.
        self.set_unshard_in_backward(False)
    return nn.Embedding.forward(self, indices.to(self.weight.device))


class Qwen4ForVerl(Qwen4MoeForConditionalGeneration):
    """Keep full-trajectory Qwen4 positions and let verl apply the SFT mask."""

    _no_split_modules = ["Qwen4MoeTextDecoderLayer", "Qwen4MoeVisionBlock"]

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault("use_kernels", False)
        return super().from_pretrained(*args, **kwargs)

    def __init__(self, config):
        super().__init__(config)
        # Calling the head lets its own FSDP2 hooks gather and reshard the weight.
        self.lm_head.forward = MethodType(project, self.lm_head)
        for module in self.model.modules():
            if isinstance(module, Qwen4MoeTextNGramEmbedding):
                embedding = module.ngram_embedding
                # The parameter is on CPU until the embedding's FSDP2 pre-forward hook.
                embedding.forward = MethodType(lookup, embedding)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        for layer in self.model.language_model.layers:
            if layer.ple is not None and isinstance(layer.ple.ple_embedding, Qwen4MoeTextNGramEmbedding):
                # Recomputing this layer would all-gather the N-gram table a second time.
                layer.gradient_checkpointing = False

    def forward(self, input_ids=None, position_ids=None, temperature=None, **kwargs):
        if temperature is None:
            return super().forward(input_ids=input_ids, position_ids=position_ids, **kwargs)
        if kwargs.get("image_grid_thw") is not None:
            kwargs["mm_token_type_ids"] = input_ids.eq(self.config.image_token_id).int()
        # Qwen4 computes M-RoPE from the modality IDs and the visual grids.
        offload = input_ids.shape[-1] > 32_768
        activation_storage = torch.autograd.graph.save_on_cpu() if offload else nullcontext()
        with activation_storage:
            hidden = self.model(input_ids=input_ids, **kwargs).last_hidden_state
            log_probs, entropy = self.lm_head(hidden, input_ids.roll(-1, dims=-1), temperature)
        return CausalLMOutputForPPO(
            log_probs=log_probs.reshape_as(input_ids),
            entropy=entropy.reshape_as(input_ids),
        )


enable_sparse_training()
AutoModelForImageTextToText.register(Qwen4MoeConfig, Qwen4ForVerl, exist_ok=True)
