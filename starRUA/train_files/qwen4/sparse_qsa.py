"""Bound Qwen4's sparse-attention routing and MoE activation memory for single-trajectory training."""

from functools import partial
import math

import torch
from nemo_automodel.components.models.qwen3_8_flash_next.fa4_qsa import fa4_sparse_gqa_attention
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


@torch.no_grad()
def index_routes(indexer, hidden_states, position_embeddings, attention_mask, chunk_rows):
    """Yield native Qwen4 compression routes a block of queries at a time."""
    batch, length, _ = hidden_states.shape
    if attention_mask.ndim != 2 or attention_mask.shape[-1] != length + 1:
        raise ValueError("Qwen4 sparse SFT requires the cumulative attention mask for a full trajectory")
    shape = (batch, length, -1, indexer.index_head_dim)
    cos, sin = position_embeddings
    query, key = torch.split(
        indexer.index_qk_proj(hidden_states),
        [indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim],
        dim=-1,
    )
    query = hf.apply_rotary_pos_emb(indexer.q_layernorm(query.reshape(shape)), cos=cos, sin=sin, unsqueeze_dim=2)
    key = key.reshape(shape).squeeze(2)
    width = cos.shape[-1]
    values = torch.cat((key, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
    group_size = indexer.compress_ratio
    groups, _ = hf.prepare_compression_groups(values, attention_mask, group_size=group_size)
    keys, group_cos, group_sin = groups.split([indexer.index_head_dim, width, width], dim=-1)
    grouped = indexer.k_layernorm(keys.float().mean(dim=2).to(key.dtype))
    grouped = hf.apply_rotary_pos_emb(
        grouped.unsqueeze(2), cos=group_cos[:, :, 0], sin=group_sin[:, :, 0], unsqueeze_dim=2
    ).squeeze(2)
    for start in range(0, length, chunk_rows):
        end = min(length, start + chunk_rows)
        visible_keys = grouped[:, : (end + group_size - 1) // group_size]
        scores = torch.matmul(query[:, start:end].float(), visible_keys.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(indexer.index_head_dim)
        # The native selector uses the trailing query window of the supplied cumulative mask.
        routes = hf.select_compression_indices(
            scores, attention_mask[:, : end + 1], indexer.token_budget, group_size=group_size
        )
        yield start, end, routes


def bounded_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    if cache is not None or attention_mask is None:
        raise ValueError("Qwen4 sparse SFT requires a full trajectory, its cumulative mask and use_cache=False")
    batch, length, _ = hidden_states.shape
    shape = (batch, length, -1, self.head_dim)
    query, gate = self.q_proj(hidden_states).view(batch, length, -1, 2 * self.head_dim).chunk(2, dim=-1)
    query = self.q_norm(query.reshape(shape))
    key = self.k_norm(self.k_proj(hidden_states).view(shape))
    value = self.v_proj(hidden_states).view(shape)
    cos, sin = position_embeddings
    query, key = hf.apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=2)
    attend = partial(fa4_sparse_gqa_attention, softmax_scale=self.scaling)
    parts = []
    for start, end, routes in index_routes(self.indexer, hidden_states, position_embeddings, attention_mask, 1024):
        args = (query[:, start:end], key[:, :end], value[:, :end], routes)
        if torch.is_grad_enabled():
            output = checkpoint(attend, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            output = attend(*args)
        parts.append(output)
    output = torch.cat(parts, dim=1).reshape(batch, length, -1)
    output = output * torch.sigmoid(gate.reshape(batch, length, -1))
    return self.o_proj(output), None


_native_moe_forward = hf.Qwen4MoeTextSparseMoeBlock.forward


def bounded_moe(self, hidden_states):
    if hidden_states.shape[1] <= 4096:
        return _native_moe_forward(self, hidden_states)
    forward = partial(_native_moe_forward, self)
    outputs = []
    for tokens in hidden_states.split(4096, dim=1):
        tokens = tokens.contiguous()
        if torch.is_grad_enabled():
            result = checkpoint(forward, tokens, use_reentrant=False, preserve_rng_state=False)
        else:
            result = forward(tokens)
        outputs.append(result)
    return torch.cat(outputs, dim=1)


def enable_sparse_training():
    """Install the Qwen4 training kernels in this worker before constructing the model."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    hf.Qwen4MoeTextAttention.forward = bounded_forward
    hf.Qwen4MoeTextSparseMoeBlock.forward = bounded_moe
    hf.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
