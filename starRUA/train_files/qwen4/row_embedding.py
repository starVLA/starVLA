"""Row-sharded Qwen4 N-gram embeddings using exact lookups across owners."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, send_counts, receive_counts):
        ctx.send_counts = send_counts
        ctx.receive_counts = receive_counts
        result = value.new_empty((sum(receive_counts), *value.shape[1:]))
        dist.all_to_all_single(
            result, value.contiguous(), output_split_sizes=receive_counts, input_split_sizes=send_counts
        )
        return result

    @staticmethod
    def backward(ctx, grad):
        result = grad.new_empty((sum(ctx.send_counts), *grad.shape[1:]))
        dist.all_to_all_single(
            result, grad.contiguous(), output_split_sizes=ctx.send_counts, input_split_sizes=ctx.receive_counts
        )
        return result, None, None


class OwnedNgramEmbedding(nn.Module):
    def __init__(self, embedding, device):
        super().__init__()
        self.world = dist.get_world_size()
        self.rank = dist.get_rank()
        rows = embedding.weight.shape[0]
        if rows % self.world:
            raise ValueError(f"Cannot split {rows} N-gram rows evenly across {self.world} ranks")
        self.rows = rows // self.world
        self.start = self.rank * self.rows
        local_weight = embedding.weight.detach().narrow(0, self.start, self.rows).to(device=device, copy=True)
        self.weight = nn.Parameter(local_weight)
        # Owners receive summed gradients from every replica. Match FSDP's gradient averaging.
        self.weight.register_hook(lambda grad: grad / self.world)

    def forward(self, ids):
        unique, inverse = torch.unique(ids.reshape(-1), sorted=True, return_inverse=True)
        owners = torch.div(unique, self.rows, rounding_mode="floor")
        sending = torch.bincount(owners, minlength=self.world)
        receiving = torch.empty_like(sending)
        dist.all_to_all_single(receiving, sending)
        outgoing, incoming = sending.tolist(), receiving.tolist()

        requested = ids.new_empty(sum(incoming))
        dist.all_to_all_single(requested, unique, output_split_sizes=incoming, input_split_sizes=outgoing)
        vectors = F.embedding(requested - self.start, self.weight)
        received = _Exchange.apply(vectors, incoming, outgoing)
        return received[inverse].reshape(*ids.shape, self.weight.shape[-1])
