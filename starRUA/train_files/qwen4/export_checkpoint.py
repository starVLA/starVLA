"""Export a complete Qwen4 FSDP2 checkpoint as sharded Hugging Face safetensors, on CPU."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil

from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch


ENGRAM = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")
DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "BOOL": torch.bool,
}
INDEX_NAME = "model.safetensors.index.json"


def load_checkpoint(checkpoint, validate_only):
    step = int((checkpoint / "COMPLETE").read_text())
    match = re.fullmatch(r"step-(\d+)", checkpoint.name)
    if not match or int(match[1]) != step:
        raise ValueError(f"{checkpoint} and its COMPLETE marker must name the same step")
    weights = []
    sources = []
    for pattern in ("rank", "masters"):
        expected = {f"{pattern}{rank:02d}.pt" for rank in range(8)}
        if {p.name for p in checkpoint.glob(f"{pattern}*.pt")} != expected:
            raise ValueError(f"{checkpoint} must contain all eight {pattern} shards")
    for rank in range(8):
        path = checkpoint / f"rank{rank:02d}.pt"
        masters_path = checkpoint / f"masters{rank:02d}.pt"
        # Meta storage validates shard structure without loading the large FP32 master copies.
        masters = torch.load(masters_path, map_location="meta", mmap=True, weights_only=True)
        state = torch.load(path, map_location="meta" if validate_only else "cpu", mmap=True, weights_only=True)
        values = state["model"]
        if state["step"] != step or not values or len(masters) != len(values):
            raise ValueError(f"Invalid model/master state for rank {rank} at step {step}")
        if len(state["optimizer"]["states"]) != len(masters):
            raise ValueError(f"Invalid AdamW state for rank {rank}")
        for param, master in zip(values.values(), masters, strict=True):
            if param.shape != master.shape or master.dtype != torch.float32:
                raise ValueError(f"FP32 master shard differs from its model parameter on rank {rank}")
        weights.append(values)
        sources.extend((path, masters_path))
    return step, weights, sources


def shard_schema(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {
            key: (tuple(handle.get_slice(key).get_shape()), handle.get_slice(key).get_dtype()) for key in handle.keys()
        }


def embedding_rows(shards, offset, rows):
    parts = []
    for shard in shards:
        if offset >= len(shard):
            offset -= len(shard)
            continue
        count = min(rows, len(shard) - offset)
        parts.append(shard.narrow(0, offset, count))
        rows -= count
        if rows == 0:
            break
        offset = 0
    if rows:
        raise ValueError("N-gram owners do not cover the requested export rows")
    return torch.cat(parts, dim=0)


def export(base, checkpoint, dest, validate_only=False):
    base, checkpoint, dest = map(Path, (base, checkpoint, dest))
    step, weights, sources = load_checkpoint(checkpoint, validate_only)
    index_bytes = (base / INDEX_NAME).read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    groups = defaultdict(list)
    for key, filename in index.items():
        if Path(filename).name != filename:
            raise ValueError(f"Unexpected shard filename in HF index: {filename}")
        groups[filename].append(key)

    schemas = {file: shard_schema(base / file) for file in groups}
    for file, keys in groups.items():
        if set(keys) != schemas[file].keys():
            raise ValueError(f"HF index and shard header disagree: {file}")
    engrams = {key: ENGRAM.fullmatch(key) for key in index if ENGRAM.fullmatch(key)}
    prefixes = {match[1] for match in engrams.values()}
    if len(prefixes) != 1:
        raise ValueError("Expected one N-gram embedding split into numbered base-model shards")
    prefix = prefixes.pop()
    owned_key = prefix + ".weight"
    parent = prefix.rsplit(".", 1)[0]
    base_only = {
        f"{parent}.{name}" for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
    }
    base_only.update(key for key in index if key.startswith("mtp."))
    expected = (set(index) - engrams.keys() - base_only) | {owned_key}
    if any(shard.keys() != expected for shard in weights):
        raise ValueError("Checkpoint keys differ from the trainable Qwen4 parameters in the base index")

    owners = [shard[owned_key] for shard in weights]
    offsets = {}
    next_row = 0
    for key in sorted(engrams, key=lambda name: int(engrams[name][2])):
        shape, _ = schemas[index[key]][key]
        if not shape or any(tuple(t.shape[1:]) != shape[1:] for t in owners):
            raise ValueError(f"Invalid N-gram embedding shape for {key}")
        offsets[key] = next_row
        next_row += shape[0]
    if sum(len(t) for t in owners) != next_row:
        raise ValueError("Number of N-gram rows differs from the base index")
    for key in expected - {owned_key}:
        shape, _ = schemas[index[key]][key]
        shards = [rank[key] for rank in weights]
        if (
            not shape
            or any(tuple(t.shape[1:]) != shape[1:] for t in shards)
            or sum(len(t) for t in shards) != shape[0]
        ):
            raise ValueError(f"Invalid FSDP2 leading-dimension shards for {key}")
    if validate_only:
        return {"step": step, "checkpoint_files": len(groups), "model_tensor_keys": len(index)}

    sources.extend(base / file for file in groups)
    signatures = []
    for path in sorted(sources):
        info = path.stat()
        signatures.append((str(path.resolve()), info.st_size, info.st_mtime_ns))
    fingerprint = hashlib.sha256(index_bytes + json.dumps(signatures).encode()).hexdigest()
    receipt = {
        "step": step,
        "model": "Qwen4-35B-A3B",
        "source_checkpoint": str(checkpoint.resolve()),
        "checkpoint_files": len(groups),
        "model_tensor_keys": len(index),
        "source_fingerprint": fingerprint,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A prior interrupted export can reuse completed, atomically written shards of these exact sources.
    stage = dest.with_name(f".{dest.name}.{fingerprint[:16]}.staging")
    lock_path = dest.with_name(f".{dest.name}.export.lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            receipt_path = dest / "VERIFIED.json"
            if not receipt_path.is_file() or json.loads(receipt_path.read_text()) != receipt:
                raise FileExistsError(f"Output already exists and belongs to another export: {dest}")
            if (dest / INDEX_NAME).read_bytes() != index_bytes or any(
                shard_schema(dest / file) != schemas[file] for file in groups
            ):
                raise ValueError(f"Incomplete published export: {dest}")
            return receipt
        stage.mkdir(exist_ok=True)
        for file, keys in groups.items():
            path = stage / file
            if path.is_file():
                try:
                    if shard_schema(path) == schemas[file]:
                        continue
                except SafetensorError:
                    # A damaged staging file is re-created from the immutable checkpoint.
                    pass
            tensors = {}
            with safe_open(base / file, framework="pt", device="cpu") as original:
                for key in keys:
                    shape, dtype = schemas[file][key]
                    if key in offsets:
                        value = embedding_rows(owners, offsets[key], shape[0])
                    elif key in base_only:
                        value = original.get_tensor(key)
                    else:
                        value = torch.cat([rank[key] for rank in weights], dim=0)
                    tensors[key] = value.to(DTYPES[dtype]).contiguous()
            partial = path.with_name(file + ".partial")
            save_file(tensors, partial, metadata={"format": "pt"})
            del tensors, value
            if shard_schema(partial) != schemas[file]:
                raise ValueError(f"Exported header differs from the base model: {file}")
            partial.replace(path)
        for path in base.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and path.name != "VERIFIED.json":
                shutil.copy2(path, stage / path.name)
            elif path.name == "tokenizer-compat" and path.is_dir():
                shutil.copytree(path, stage / path.name, dirs_exist_ok=True)
        (stage / "VERIFIED.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(dest)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--validate-only", action="store_true", help="Check source keys and shapes without writing weights."
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    receipt = export(args.base, args.checkpoint, args.out, args.validate_only)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
