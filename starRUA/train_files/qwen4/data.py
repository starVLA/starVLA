"""Format a cached rollout for the Qwen4 model and reproduce the eight-GPU batch order."""

import torch

ACTIVATION_OFFLOAD_THRESHOLD = 32_768


def model_batch(sample, image_id):
    """Build a single-trajectory Transformers batch from a shared cached sample."""
    ids = sample["input_ids"].unsqueeze(0)
    targets = sample["loss_mask"].bool().unsqueeze(0)
    visual_inputs = {name: value for name, value in sample.items() if name not in ("input_ids", "loss_mask")}
    return {
        **visual_inputs,
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": ids.eq(image_id).int(),
        "labels": ids.masked_fill(~targets, -100),
    }


def estimated_tokens(row):
    """Use the expanded length or the historical 512×512-frame estimate for a compact cache."""
    if "tokens" in row and "loss_tokens" in row:
        return row["tokens"]
    return row["base_tokens"] + 255 * row["frames"]


def epoch_order(rows, epoch, batch_size=8, seed=42):
    """Return rank-interleaved sample indices for a zero-based epoch.

    At the original resolution each image occupies 256 tokens after merging. The
    sampler uses that estimate to bound the total size of sequences whose activations
    are offloaded within a global batch. Epoch 0 keeps its first 100 batches fixed.
    """
    if epoch < 0 or batch_size <= 0 or not rows or len(rows) % batch_size:
        raise ValueError("Expected a nonnegative epoch and whole, nonempty global batches")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    estimates = [estimated_tokens(row) for row in rows]
    costs = [size if size > ACTIVATION_OFFLOAD_THRESHOLD else 0 for size in estimates]
    limit = max(154_000, max(costs))
    loads = [sum(costs[i] for i in order[k:k + batch_size]) for k in range(0, len(order), batch_size)]
    adjustable = range(100 if epoch == 0 else 0, len(loads))

    for batch in adjustable:
        while loads[batch] > limit:
            positions = range(batch * batch_size, (batch + 1) * batch_size)
            pos = min((j for j in positions if costs[order[j]]), key=lambda j: costs[order[j]])
            cost = costs[order[pos]]
            # Equal-distance donors are visited in ascending batch order.
            for donor in sorted(adjustable, key=lambda other: abs(batch - other)):
                if donor == batch or loads[donor] + cost > limit:
                    continue
                donor_slots = range(donor * batch_size, (donor + 1) * batch_size)
                dest = next((j for j in donor_slots if costs[order[j]] == 0), None)
                if dest is not None:
                    break
            else:
                raise ValueError(f"No batch can accept an offloaded sequence from batch {batch + 1}")
            order[pos], order[dest] = order[dest], order[pos]
            loads[batch] -= cost
            loads[donor] += cost
    return order
