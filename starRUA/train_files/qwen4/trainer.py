"""Single-node FSDP2 training for full Qwen4 multimodal trajectories."""

import fcntl
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import AutoProcessor

from starVLA.dataloader.agentic_dataset.cached_rollout import CachedRolloutDataset

from . import checkpoint
from .data import epoch_order, estimated_tokens, model_batch
from .streamed_adamw import StreamedAdamW, local


def schedule_lr(update, epoch_size, stages, warmup_ratio, peak):
    """Zero-based optimizer update within the current cosine stage."""
    for stage, epochs in enumerate(stages):
        count = epoch_size * epochs
        if update < count:
            warmup = int(count * warmup_ratio)
            if update < warmup:
                if stage == 0:
                    return peak * (update / warmup)
                return peak * update / warmup
            return peak / 2 * (1 + math.cos(math.pi * (update - warmup) / (count - warmup)))
        update -= count
    raise ValueError("Update exceeds the configured schedule")


def write_run_config(root, cfg, model_path, data_index, size):
    identity = {
        "recipe": OmegaConf.to_container(cfg, resolve=True),
        "index_sha256": hashlib.sha256(data_index.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
        "world_size": size,
    }
    path = root / "run-config.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f"Changed model, data or recipe in {root}. Use a fresh output directory.")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, indent=2) + "\n")
        tmp.replace(path)


def train(cfg):
    from .model import create_model

    rank, device_id, size = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    trainer = cfg.trainer
    stages = list(trainer.stage_epochs)
    peak_lr = float(cfg.optim.lr)
    if size != trainer.global_batch or size != int(os.environ["LOCAL_WORLD_SIZE"]):
        raise ValueError("Use one node and one trajectory per rank for each optimizer update")
    if not stages or any(type(n) is not int or n <= 0 for n in stages):
        raise ValueError("stage_epochs must contain positive integers")
    if not 0 <= cfg.optim.warmup_ratio < 1 or peak_lr <= 0 or trainer.save_every <= 0:
        raise ValueError("Invalid warmup ratio, learning rate or checkpoint interval")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.cuda.set_device(device_id)
    device = torch.device("cuda", device_id)
    model_path = Path(cfg.model.path).resolve(strict=True)
    index = Path(cfg.data.index).resolve(strict=True)
    root = Path(trainer.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if rank == 0:
            lock = stack.enter_context((root / ".train.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_run_config(root, cfg, model_path, index, size)
        dist.init_process_group("nccl", device_id=device)
        stack.callback(dist.destroy_process_group)
        torch.manual_seed(trainer.seed)
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        data = CachedRolloutDataset(index, processor, max_length=cfg.data.max_length)
        if len(data) < size or len(data) % size:
            raise ValueError("The frozen index must contain complete global batches")
        smoke = bool(trainer.validate_longest)
        epoch_size = len(data) // size
        total = 1 if smoke else epoch_size * sum(stages)
        model = create_model(model_path, device)
        parameters = list(model.parameters())
        optimizer = StreamedAdamW(
            parameters, betas=tuple(cfg.optim.betas), weight_decay=cfg.optim.weight_decay, eps=cfg.optim.eps
        )
        start = 0 if smoke else checkpoint.restore(root, model, optimizer, rank)
        metrics = stack.enter_context(checkpoint.open_metrics(root, start)) if rank == 0 else None
        previous_epoch = None
        for update in range(start, total):
            epoch, offset = divmod(update, epoch_size)
            if epoch != previous_epoch:
                if smoke:
                    by_length = sorted(range(len(data)), key=lambda i: estimated_tokens(data.entries[i]))
                    order = by_length[: size - 1] + by_length[-1:]
                else:
                    order = epoch_order(data.entries, epoch, batch_size=size, seed=cfg.data.seed)
                previous_epoch = epoch
            begin = time.monotonic()
            sample = data[order[offset * size + rank]]
            batch = {k: v.to(device) for k, v in model_batch(sample, data.image_id).items()}
            length = batch["input_ids"].numel()
            counts = torch.stack((torch.tensor(length, device=device), batch["labels"][:, 1:].ne(-100).sum()))
            dist.all_reduce(counts)
            inputs, supervised = counts.tolist()
            if not supervised:
                raise ValueError("The global batch contains no supervised next tokens")
            offload = length > trainer.activation_offload_threshold
            with torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext():
                loss = model(batch)
            (loss * (size / counts[1])).backward()
            loss_sum = loss.float().detach()
            dist.all_reduce(loss_sum)
            norm_sq = torch.zeros((), device=device)
            for p in parameters:
                if p.grad is not None:
                    norm_sq.add_(torch.linalg.vector_norm(local(p.grad).float()).square())
            dist.all_reduce(norm_sq)
            norm = norm_sq.sqrt().item()
            global_loss = (loss_sum / counts[1]).item()
            if not math.isfinite(norm) or not math.isfinite(global_loss):
                raise FloatingPointError(f"Nonfinite gradient or loss at step {update + 1}")
            lr = peak_lr if smoke else schedule_lr(update, epoch_size, stages, cfg.optim.warmup_ratio, peak_lr)
            changed = optimizer.step(lr, min(1.0, cfg.optim.clip_norm / (norm + 1e-6)))
            if smoke:
                changes = torch.tensor(int(changed), device=device)
                dist.all_reduce(changes)
                if changes.item() == 0:
                    raise RuntimeError("The validation update changed no BF16 model weights")
            step = update + 1
            if rank == 0:
                record = dict(
                    step=step,
                    epoch=epoch + 1,
                    epoch_step=offset + 1,
                    loss=global_loss,
                    gradient_norm=norm,
                    learning_rate=lr,
                    input_tokens=inputs,
                    supervised_tokens=supervised,
                    rank0_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    seconds=time.monotonic() - begin,
                )
                if smoke:
                    record["ranks_with_weight_change"] = changes.item()
                print(json.dumps(record), file=metrics)
                print(json.dumps(record), flush=True)
            if not smoke and (step % trainer.save_every == 0 or step % epoch_size == 0):
                checkpoint.save(root, model, optimizer, rank, step, epoch_size, start)
        dist.barrier()
