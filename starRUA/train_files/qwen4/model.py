"""Qwen4 MoE vision-language SFT with FSDP2 and summed assistant-token loss."""

import torch
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoConfig, AutoModelForMultimodalLM

from .row_embedding import OwnedNgramEmbedding
from .sparse_qsa import enable_sparse_training


class MultimodalSFT(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.model = base.model
        self.lm_head = base.lm_head
        self.loss_function = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")

    def forward(self, batch):
        """Sum causal cross-entropy over selected targets; the trainer supplies the global divisor."""
        labels = batch["labels"]
        inputs = {name: tensor for name, tensor in batch.items() if name != "labels"}
        hidden = self.model(**inputs, use_cache=False).last_hidden_state[:, :-1]
        targets = labels[:, 1:]
        supervised = targets.ne(-100)
        return self.loss_function(
            self.lm_head.weight,
            hidden[supervised].contiguous(),
            targets[supervised].contiguous(),
        )


def create_model(model_path, device):
    """Build the training module on the process group initialized by torchrun."""
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type != "qwen4_moe":
        raise ValueError(f"The Qwen4 SFT recipe requires qwen4_moe weights, got {config.model_type!r}")
    enable_sparse_training()
    base = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        config=config,
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
        attn_implementation="sdpa",
    )
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = MultimodalSFT(base)

    tables = [
        (name, module)
        for name, module in model.named_modules()
        if name.endswith("ngram_embedding") and isinstance(module, nn.Embedding)
    ]
    if len(tables) != 1:
        raise ValueError(f"Expected one Qwen4 N-gram embedding table, found {len(tables)}")
    name, embedding = tables.pop()
    parent, attribute = name.rsplit(".", 1)
    owned = OwnedNgramEmbedding(embedding, device)
    setattr(model.get_submodule(parent), attribute, owned)
    del embedding

    # The embedding owners exchange rows directly. FSDP must leave this parameter on its owner.
    ignored = {owned.weight}
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in (*model.model.visual.blocks, *model.model.language_model.layers):
        fully_shard(
            block,
            mp_policy=policy,
            reshard_after_forward=True,
            ignored_params=ignored.intersection(block.parameters()),
        )
    fully_shard(model, mp_policy=policy, reshard_after_forward=True, ignored_params=ignored)
    return model.train()
