"""Load cached rollouts and adapt raw or cached examples for sequence-parallel SFT."""

import hashlib
import io
import json
import os
from functools import cached_property, lru_cache
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .agentic_rollout import AgenticRolloutDataset


@lru_cache(maxsize=24)
def _open_archive(path):
    return Path(path).open("rb")


def read_observation_bytes(path, archive=None, *, root=Path(".")):
    """Resolve frame and archive paths against the directory containing the rollout index."""
    if archive is None:
        return (root / path).read_bytes()
    name, offset, size = archive
    if offset < 0 or size < 1:
        raise ValueError(f"{path}: invalid observation archive range")
    source = _open_archive((root / name).absolute())
    data = os.pread(source.fileno(), size, offset)
    if len(data) != size:
        raise ValueError(f"{path}: incomplete observation archive range")
    return data


class CachedRolloutDataset(Dataset):
    """Read a frozen rollout with expanded image spans or one placeholder per frame."""

    def __init__(self, index, processor, max_length):
        with open(index) as stream:
            self.entries = [json.loads(line) for line in stream]
        self.processor = processor
        self.max_length = max_length
        self.root = Path(index).absolute().parent
        self.image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    @cached_property
    def start_id(self):
        return self.processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")

    def __len__(self):
        return len(self.entries)

    def _load_inputs(self, entry, *, compact):
        uid = entry["uid"]
        if "packed_path" in entry:
            cache = torch.load(self.root / entry["packed_path"], map_location="cpu", weights_only=True, mmap=True)
            if cache["uid"] != uid or cache["source_sha256"] != entry["source_sha256"]:
                raise ValueError(f"{uid}: packed trajectory provenance mismatch")
            grid = cache["image_grid_thw"]
            pixels = cache["pixel_values"]
            if grid.ndim != 2 or grid.shape[1] != 3 or pixels.ndim != 2 or pixels.shape[0] != grid.prod(dim=1).sum():
                raise ValueError(f"{uid}: pixel tensor and image grid mismatch")
            return cache, {"pixel_values": pixels, "image_grid_thw": grid}

        cache = torch.load(self.root / entry["tokens_path"], map_location="cpu", weights_only=True)
        images = []
        if entry.get("format") == "native_agentic_v1":
            if (cache["uid"] != uid or cache["source_sha256"] != entry["source_sha256"]
                    or cache["row_sha256"] != entry["row_sha256"]):
                raise ValueError(f"{uid}: dialogue and token cache provenance mismatch")
            for path, digest, *archive in cache["observations"]:
                data = read_observation_bytes(path, archive[0] if archive else None, root=self.root)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"{uid}: recorded observation changed at {path}")
                with Image.open(io.BytesIO(data)) as image:
                    images.append(image.convert("RGB"))
        else:
            row = json.loads((self.root / entry["row_path"]).read_text())
            if row["uid"] != uid or not row["replay_verified"] or row["source_sha256"] != cache["source_sha256"]:
                raise ValueError(f"{uid}: replay or token cache provenance mismatch")
            for message in row["messages"]:
                if isinstance(message["content"], list):
                    for block in message["content"]:
                        if block["type"] == "image":
                            with Image.open(self.root / block["image"]) as image:
                                images.append(image.convert("RGB"))
        if compact and len(images) != entry["frames"]:
            raise ValueError(f"{uid}: image count differs from the frozen index")
        return cache, self.processor.image_processor(images=images, return_tensors="pt")

    def __getitem__(self, index):
        entry = self.entries[index]
        uid = entry["uid"]
        # Older indices store the expanded length; compact indices store the length before image expansion.
        compact = "base_tokens" in entry and not ("tokens" in entry and "loss_tokens" in entry)
        cached_length = entry["base_tokens"] if compact else entry["tokens"]
        target_count = entry["supervised_tokens"] if compact else entry["loss_tokens"]
        if cached_length > self.max_length:
            raise ValueError(f"{uid}: {cached_length} tokens exceed {self.max_length}")

        cache, pixels = self._load_inputs(entry, compact=compact)
        ids, mask = cache["input_ids"].long(), cache["loss_mask"]
        if (cached_length < 1 or ids.shape != (cached_length,) or mask.shape != ids.shape or mask[0] != 0
                or not ((mask == 0) | (mask == 1)).all() or target_count <= 0 or mask.sum().item() != target_count):
            raise ValueError(f"{uid}: invalid token sequence or supervision mask")

        grid = pixels["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size
        if grid.ndim != 2 or grid.shape[1] != 3 or (grid <= 0).any() or (grid[:, 1:] % merge_size).any():
            raise ValueError(f"{uid}: invalid image grid for spatial merge size {merge_size}")
        widths = grid.prod(dim=1) // merge_size**2
        image_tokens = ids.eq(self.image_id)
        if mask[image_tokens].any():
            raise ValueError(f"{uid}: image placeholders cannot be supervision targets")

        if compact:
            frames = entry["frames"]
            if (mask.dtype != torch.bool or cache["source_frames"] != frames or len(grid) != frames
                    or image_tokens.sum().item() != frames or pixels["pixel_values"].shape[0] != grid.prod(dim=1).sum()):
                raise ValueError(f"{uid}: frame count, image grid or compact cache mismatch")
            length = cached_length - frames + widths.sum().item()
            if length > self.max_length:
                raise ValueError(f"{uid}: expanded sequence length {length} exceeds {self.max_length}")
            repeats = torch.ones_like(ids)
            repeats[image_tokens] = widths
            positions = torch.repeat_interleave(torch.arange(cached_length), repeats, output_size=length)
            ids, mask = ids[positions], mask[positions]
            visual_inputs = dict(pixels)
        else:
            starts = (ids == self.start_id).nonzero().flatten() + 1
            edges = torch.diff(torch.nn.functional.pad(image_tokens.int(), (1, 1)))
            begins = (edges == 1).nonzero().flatten()
            ends = (edges == -1).nonzero().flatten()
            if not torch.equal(starts, begins) or not torch.equal(ends - begins, widths):
                raise ValueError(f"{uid}: image grid, placeholder order or loss mask mismatch")
            visual_inputs = {"image_grid_thw": grid}

        return {
            **visual_inputs,
            "input_ids": ids,
            "loss_mask": mask.long(),
            "pixel_values": pixels["pixel_values"].to(torch.bfloat16),
        }


def _rollout_position_ids(ids, image_starts, grid, merge_size):
    """Build one sequence index and three Qwen image/text rotary indices before sharding."""
    sequence = torch.arange(len(ids), device=ids.device)
    positions = sequence.repeat(4, 1)
    cursor = 0
    offset = 0
    for start, (frames, height, width) in zip(image_starts, grid, strict=True):
        # Text advances all axes together. Each image occupies a grid in rotary space.
        positions[1:, cursor:start] -= offset
        height //= merge_size
        width //= merge_size
        end = start + frames * height * width
        axes = [torch.arange(size, device=ids.device) for size in (frames, height, width)]
        image_positions = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
        positions[1:, start:end] = image_positions + start - offset
        offset += end - start - max(height, width)
        cursor = end
    positions[1:, cursor:] -= offset
    return positions


class VerlRolloutDataset(Dataset):
    """Adapt raw conversation JSONL or a cached index to verl's unpadded SFT tensor layout."""

    def __init__(self, parquet_files, tokenizer, config, processor, max_samples=-1):
        self.format = getattr(config, "format", "cached")
        dataset_cls = {"cached": CachedRolloutDataset, "rollout": AgenticRolloutDataset}.get(self.format)
        if dataset_cls is None:
            raise ValueError(f"Unknown StarRUA data format {self.format!r}. Choose 'rollout' or 'cached'.")
        files = [parquet_files] if isinstance(parquet_files, (str, Path)) else parquet_files
        self.dataset = torch.utils.data.ConcatDataset(
            [dataset_cls(path, processor, config.max_length) for path in files]
        )
        self.size = len(self.dataset) if max_samples < 0 else min(max_samples, len(self.dataset))
        self.vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.merge_size = processor.image_processor.merge_size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index < 0:
            index += self.size
        if not 0 <= index < self.size:
            raise IndexError(index)
        row = self.dataset[index]
        ids = row["input_ids"]
        starts = (ids.eq(self.vision_start_id).nonzero().flatten() + 1).tolist()
        multimodal = {}
        grid = []
        if "image_grid_thw" in row:
            grid = row["image_grid_thw"].tolist()
            multimodal = {"pixel_values": row["pixel_values"].to(torch.bfloat16), "image_grid_thw": row["image_grid_thw"]}
        loss_mask = row["labels"].ne(-100).long() if self.format == "rollout" else row["loss_mask"]
        return {
            "input_ids": ids,
            "loss_mask": loss_mask,
            "position_ids": _rollout_position_ids(ids, starts, grid, self.merge_size),
            # An empty dict keeps text and multimodal examples batchable in either order.
            "multi_modal_inputs": multimodal,
        }
