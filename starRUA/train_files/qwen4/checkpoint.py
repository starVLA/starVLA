"""Save FSDP2 local shards and the corresponding FP32 AdamW master weights."""

import json
import shutil
import time

import torch
import torch.distributed as dist

from .streamed_adamw import local


def snapshots(root):
    paths = (root / "checkpoints").glob("step-*")
    return sorted(
        (p for p in paths if p.name[5:].isdigit() and (p / "COMPLETE").is_file()), key=lambda p: int(p.name[5:])
    )


def restore(root, model, optimizer, rank):
    saved = snapshots(root)
    if not saved:
        return 0
    path = saved[-1]
    step = int((path / "COMPLETE").read_text())
    state = torch.load(path / f"rank{rank:02d}.pt", map_location="cpu", mmap=True, weights_only=True)
    if state["step"] != step or state["world_size"] != dist.get_world_size():
        raise ValueError(f"Incompatible checkpoint shard in {path}")
    if state["model"].keys() != dict(model.named_parameters()).keys():
        raise ValueError(f"Model parameter names changed since {path}")
    masters = torch.load(path / f"masters{rank:02d}.pt", map_location="cpu", mmap=True, weights_only=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            local(parameter).copy_(state["model"][name])
        for dest, value in zip(optimizer.masters, masters, strict=True):
            dest.copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return step


def save(root, model, optimizer, rank, step, epoch_size, resume_step):
    parent = root / "checkpoints"
    final = parent / f"step-{step:04d}"
    staging = final.with_suffix(".staging")
    staging.mkdir(parents=True, exist_ok=True)
    torch.save(optimizer.masters, staging / f"masters{rank:02d}.pt")
    torch.save(
        {
            "step": step,
            "world_size": dist.get_world_size(),
            "model": {name: local(p).detach().cpu() for name, p in model.named_parameters()},
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        },
        staging / f"rank{rank:02d}.pt",
    )
    dist.barrier()
    if rank == 0:
        (staging / "COMPLETE").write_text(f"{step}\n")
        staging.rename(final)
        recovery = [p for p in snapshots(root) if int(p.name[5:]) % epoch_size]
        for p in recovery[:-2]:
            if int(p.name[5:]) != resume_step:
                # Renaming first keeps partially removed directories invisible to resume.
                retired = p.with_name(f".retired-{p.name}")
                p.rename(retired)
                shutil.rmtree(retired)
    dist.barrier()


def open_metrics(root, first_step):
    """Keep checkpointed history and archive any later rows from an interrupted attempt."""
    path = root / "training-metrics.jsonl"
    if path.exists():
        original = path.read_bytes()
        kept = []
        for line in original.splitlines(keepends=True):
            if len(kept) == first_step:
                break
            record = json.loads(line)
            if record["step"] != len(kept) + 1:
                raise ValueError(f"Unordered metrics in {path}")
            kept.append(line)
        if len(kept) != first_step:
            raise ValueError(f"Missing metrics through checkpoint step {first_step}")
        prefix = b"".join(kept)
        if prefix != original:
            (root / f"metrics-before-resume-{time.time_ns()}.jsonl").write_bytes(original)
            staging = path.with_suffix(".tmp")
            staging.write_bytes(prefix)
            staging.replace(path)
    elif first_step:
        raise FileNotFoundError(path)
    return path.open("a", buffering=1)
