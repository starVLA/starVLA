"""Compatibility with the original Qwen4 single-trajectory dataset API."""

from starRUA.train_files.qwen4.data import (
    ACTIVATION_OFFLOAD_THRESHOLD,
    epoch_order,
    estimated_tokens,
    model_batch,
)

from .cached_rollout import CachedRolloutDataset

__all__ = ["ACTIVATION_OFFLOAD_THRESHOLD", "Qwen4RolloutDataset", "estimated_tokens"]


class Qwen4RolloutDataset(CachedRolloutDataset):
    def __init__(self, index_path, processor, max_length=164_096):
        super().__init__(index_path, processor, max_length)

    @property
    def rows(self):
        return self.entries

    @rows.setter
    def rows(self, value):
        self.entries = value

    def __getitem__(self, index):
        return model_batch(super().__getitem__(index), self.image_id)

    def epoch_order(self, epoch, batch_size=8, seed=42):
        return epoch_order(self.entries, epoch, batch_size, seed)
