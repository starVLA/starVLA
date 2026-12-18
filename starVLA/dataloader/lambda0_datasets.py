"""Bridge prepared upstream simulation bundles to starVLA list examples."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset

from examples.modelExtensions.OpenLambda.lambda0_bridge import read_bundle, training_datasets


def to_example(sample):
    images = [image for image, valid in zip(sample["image_input"], sample["image_mask"], strict=True) if valid]
    return {
        "image": images,
        "lang": sample["language_instruction"],
        "state": sample["proprio"].numpy(),
        "action": sample["action"].numpy(),
        "proprio_valid_mask": sample["proprio_valid_mask"].numpy(),
        "action_valid_mask": sample["action_valid_mask"].numpy(),
        "action_space_id": int(sample["action_space_id"]),
        "embodiment_id": int(sample["embodiment_id"]),
        "dataset_name": sample["dataset_name"],
        "normalization": "lambda0_q01_q99",
    }


def collate_examples(batch):
    return batch


class Lambda0Dataset(IterableDataset):
    def __init__(self, cfg):
        super().__init__()
        from lambda0.data.dataset import InfiniteDataReader

        data = cfg.datasets.vla_data
        bundle, datasets, _ = training_datasets(data)
        _, manifest = read_bundle(bundle)
        # Accelerate owns process sharding. Upstream only partitions its workers.
        self.reader = InfiniteDataReader(
            str(bundle / "train"),
            num_actions=50,
            training=True,
            dataset_names=list(datasets),
            data_root=str(Path(data.data_root_dir).resolve()),
            sampling_plan=manifest.get("sampling"),
            sampling_seed=int(cfg.seed),
            image_max_pixels=data.get("image_max_pixels"),
            shard_index=0,
            num_shards=1,
        )
        # Force the normalizer to the same checkpoint-owned file validated above.
        for name, meta in self.reader.metas.items():
            meta["normalization_path"] = str(bundle / "stats" / f"{name}.json")

    def __iter__(self):
        for sample in self.reader:
            yield to_example(sample)


def make_lambda0_dataloader(cfg):
    from lambda0.data import worker_init_fn

    data = cfg.datasets.vla_data
    workers = int(data.get("num_workers", 0))
    return DataLoader(
        Lambda0Dataset(cfg),
        batch_size=int(data.per_device_batch_size),
        num_workers=workers,
        collate_fn=collate_examples,
        worker_init_fn=worker_init_fn,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
