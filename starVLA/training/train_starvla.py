# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA uses native PyTorch + Accelerate + DeepSpeed, keeping the training loop explicit.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if-else chains).
"""

# Standard Library
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Opt-in speed preset (disabled by default unless --speed_preset or STARVLA_PRESET is set).
from starVLA.training.trainer_utils.speed_preset import apply_speed_preset_from_env_or_argv

_ACTIVE_SPEED_PRESET = apply_speed_preset_from_env_or_argv(
    sys.argv[1:], repo_root=Path(_REPO_ROOT)
)

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu  # noqa: F401 - importing enables NPU support.
    from torch_npu.contrib import transfer_to_npu  # noqa: F401 - installs CUDA-to-NPU mappings.
except ImportError:
    pass

import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, normalize_dotlist_args

deepspeed_plugin = None if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin)
accelerator.print(accelerator.state)


def _unwrap_model(accelerator, model):
    """Avoid importing a broken optional DeepSpeed install in single-GPU mode."""
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def _get_state_dict(accelerator, model):
    if accelerator.distributed_type == DistributedType.FSDP:
        # Every shard owner participates in reconstructing the export on rank zero.
        return accelerator.get_state_dict(model)
    ds_plugin = getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None)
    if accelerator.distributed_type == DistributedType.DEEPSPEED and getattr(ds_plugin, "zero_stage", None) == 3:
        return accelerator.get_state_dict(model)
    if not accelerator.is_main_process:
        return None
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return _unwrap_model(accelerator, model).state_dict()
    return accelerator.get_state_dict(model)


# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def _has_deepspeed_moe_params(param_groups) -> bool:
    for group in param_groups:
        for param in group.get("params", []):
            if getattr(param, "allreduce", True) is False and hasattr(param, "group_name"):
                return True
    return False


def _split_deepspeed_moe_param_groups(param_groups):
    if not _has_deepspeed_moe_params(param_groups):
        return param_groups
    from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer

    return split_params_into_different_moe_groups_for_optimizer(param_groups)


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    param_groups = _split_deepspeed_moe_param_groups(param_groups)
    if os.environ.get("OPT_TRITON_ADAMW", "0") == "1" and torch.cuda.is_available():
        from starVLA.training.trainer_utils.triton_adamw import TritonFusedAdamW

        opt_cls = TritonFusedAdamW
    else:
        opt_cls = torch.optim.AdamW
    optimizer = opt_cls(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=cfg.trainer.optimizer.get("fused", True),
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # Strip keys unknown to transformers' get_scheduler before passing kwargs.
    sched_kwargs = {k: v for k, v in cfg.trainer.scheduler_specific_kwargs.items()}
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=sched_kwargs,
    )

    return optimizer, lr_scheduler


def _compute_grad_norm_gpu(parameters, norm_type: float = 2.0) -> Optional[torch.Tensor]:
    """Compute global L2 gradient norm asynchronously on GPU via multi-tensor foreach_norm (no CPU sync)."""
    if float(norm_type) != 2.0:
        return None
    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    first_device = None
    for p in parameters:
        g = p.grad
        if g is None:
            continue
        if g.device.type != "cuda":
            return None
        if first_device is None:
            first_device = g.device
        key = (g.device, g.dtype)
        lst = grouped.get(key)
        if lst is None:
            grouped[key] = [g]
        else:
            lst.append(g)
    if not grouped:
        return torch.zeros((), device=first_device or "cuda", dtype=torch.float32)
    group_norms = []
    for _, grads in grouped.items():
        per_tensor_norms = torch._foreach_norm(grads, 2.0)
        gn = torch.linalg.vector_norm(torch.stack(per_tensor_norms).float(), 2.0)
        group_norms.append(gn.to(first_device))
    if len(group_norms) == 1:
        return group_norms[0]
    return torch.linalg.vector_norm(torch.stack(group_norms), 2.0)


def _fast_clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0) -> torch.Tensor:
    """Lossless multi-tensor gradient clipping that avoids PyTorch's mixed-dtype foreach_mul_ fallback.

    Standard ``torch.nn.utils.clip_grad_norm_`` passes an FP32 0-D ``clip_coef`` tensor into
    ``torch._foreach_mul_(bf16_grads, clip_coef)``, which falls back to per-tensor kernels on CUDA
    for mixed BF16/FP32 models. Grouping by (device, dtype) and scaling with a Python float preserves
    FP32 scalar precision while running full multi-tensor CUDA kernels and skipping the write pass
    entirely when ``total_norm <= max_norm``.
    """
    max_norm = float(max_norm)
    norm_type = float(norm_type)
    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    first_device = None
    for p in parameters:
        g = p.grad
        if g is None:
            continue
        if first_device is None:
            first_device = g.device
        key = (g.device, g.dtype)
        lst = grouped.get(key)
        if lst is None:
            grouped[key] = [g]
        else:
            lst.append(g)

    if not grouped:
        return torch.tensor(0.0)

    if norm_type != 2.0 or any(dev.type != "cuda" for dev, _ in grouped):
        all_params = [p for p in parameters]
        return torch.nn.utils.clip_grad_norm_(all_params, max_norm, norm_type=norm_type)

    group_norms = []
    for (dev, _), grads in grouped.items():
        per_tensor_norms = torch._foreach_norm(grads, 2.0)
        gn = torch.linalg.vector_norm(torch.stack(per_tensor_norms).float(), 2.0)
        group_norms.append(gn.to(first_device))

    if len(group_norms) == 1:
        total_norm = group_norms[0]
    else:
        total_norm = torch.linalg.vector_norm(torch.stack(group_norms), 2.0)

    clip_coef_val = max_norm / (float(total_norm.item()) + 1e-6)
    if clip_coef_val < 1.0:
        for _, grads in grouped.items():
            torch._foreach_mul_(grads, clip_coef_val)
    return total_norm


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()
        self._opt_fast_clip_grad = os.environ.get("OPT_FAST_CLIP_GRAD", "0") == "1"
        self._opt_fused_clip_adamw = os.environ.get("OPT_FUSED_CLIP_ADAMW", "0") == "1"
        self._opt_triton_adamw = os.environ.get("OPT_TRITON_ADAMW", "0") == "1"
        self._opt_overlap_zero_grad = os.environ.get("OPT_OVERLAP_ZERO_GRAD", "0") == "1"
        self._opt_overlap_grad_norm = os.environ.get("OPT_OVERLAP_GRAD_NORM", "0") == "1"
        self._opt_prefetch_batch = os.environ.get("OPT_PREFETCH_BATCH", "0") == "1"
        self._grads_already_cleared = False
        self._prefetch_executor = None
        self._prefetch_future = None

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Save config snapshots upfront so that even if a later setup step
        # (ckpt load / DeepSpeed init / dataloader build) crashes, the
        # produced run dir is still introspectable / from_pretrained-able.
        self._save_initial_configs()

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        save_artifacts = getattr(self.model, "save_training_artifacts", None)
        if save_artifacts is not None:
            if self.accelerator.is_main_process:
                save_artifacts(self.config.output_dir)
            self.accelerator.wait_for_everyone()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        if getattr(self.accelerator, "is_fsdp2", False):
            from torch.distributed.fsdp import register_fsdp_forward_method

            register_fsdp_forward_method(self.model, "predict_action")

        self._setup_overlap_grad_norm()
        self._init_wandb()

    def _setup_overlap_grad_norm(self):
        """Overlap non-vision/non-embed L2 grad norm on a side stream while Vision backward runs."""
        if not (self._opt_overlap_grad_norm and self._opt_triton_adamw):
            return
        if self.config.trainer.gradient_clipping is None:
            return
        if self.accelerator.gradient_accumulation_steps != 1:
            return
        if dist.is_initialized() or getattr(self.accelerator, "scaler", None) is not None:
            return
        cand_opt = self.optimizer.optimizer if hasattr(self.optimizer, "optimizer") else self.optimizer
        if not hasattr(cand_opt, "start_overlap_grad_norm"):
            return
        unwrapped = _unwrap_model(self.accelerator, self.model)
        qwen_iface = getattr(unwrapped, "qwen_vl_interface", None)
        if qwen_iface is None or not hasattr(qwen_iface, "_on_vis_bwd_launched"):
            return
        qwen_m = getattr(getattr(qwen_iface, "model", None), "model", None)
        visual = getattr(qwen_m, "visual", None)
        lm = getattr(qwen_m, "language_model", None)
        lm_layers = getattr(lm, "layers", None) if lm is not None else None
        if visual is None or lm_layers is None:
            return
        # Strictly overlap ONLY language_model.layers params: in the autograd DAG, cg_llm_bwd
        # is a strict causal predecessor of cg_vis_bwd, so every lm.layers param grad is
        # 100% finalized before ev_before_vis fires (unlike sibling branches such as action_encoder).
        ready_ids = {id(p) for p in lm_layers.parameters()}
        deferred_ids = {
            id(p)
            for g in cand_opt.param_groups
            for p in g["params"]
            if id(p) not in ready_ids
        }
        deferred_frozen = frozenset(deferred_ids)

        def _on_vis_bwd(ev_before_vis):
            cand_opt.start_overlap_grad_norm(ev_before_vis, deferred_frozen)

        qwen_iface._on_vis_bwd_launched = _on_vis_bwd

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        # Rendezvous after rank-0 W&B init. Otherwise a slow or failing init on
        # rank 0 lets the other ranks reach the first collective alone and
        # eventually hit an NCCL watchdog timeout.
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        state_dict = _get_state_dict(self.accelerator, self.model)
        state_dict = self._materialize_qwen_moe_ep_state_dict(state_dict)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and rank == 0:
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            # Streaming datasets need not have a finite length/epoch boundary.
            try:
                batches_per_epoch = len(self.vla_train_dataloader)
            except TypeError:
                batches_per_epoch = None
            if batches_per_epoch:
                metrics["epoch"] = round(self.completed_steps / batches_per_epoch, 2)
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch_raw(self):
        """Get next batch synchronously from dataloader iterator."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def _fetch_and_stage_next_batch(self):
        """Fetch next batch and pre-stage pure-CPU image bytes & tokenization off the critical path."""
        batch_vla = self._get_next_batch_raw()
        try:
            unwrapped = _unwrap_model(self.accelerator, self.model)
            prep_fn = getattr(unwrapped, "prepare_batch_cpu", None)
            if prep_fn is not None:
                prep_fn(batch_vla)
            else:
                qwen_iface = getattr(unwrapped, "qwen_vl_interface", None)
                stage_fn = getattr(qwen_iface, "stage_qwenvl_cpu_inputs", None)
                if stage_fn is not None and batch_vla:
                    images = [ex["image"] for ex in batch_vla]
                    instructions = [ex["lang"] for ex in batch_vla]
                    stage_fn(images, instructions)
        except Exception:
            pass
        return batch_vla

    def _maybe_submit_prefetch(self):
        if (
            self._opt_prefetch_batch
            and self._prefetch_executor is not None
            and self._prefetch_future is None
            and (self.completed_steps + 1) < self.config.trainer.max_train_steps
        ):
            self._prefetch_future = self._prefetch_executor.submit(self._fetch_and_stage_next_batch)

    def _shutdown_prefetch(self):
        fut = self._prefetch_future
        self._prefetch_future = None
        if fut is not None:
            try:
                fut.result()
            except Exception:
                pass
        ex = self._prefetch_executor
        self._prefetch_executor = None
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        if self._prefetch_future is not None:
            fut = self._prefetch_future
            self._prefetch_future = None
            return fut.result()
        return self._get_next_batch_raw()

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        if self._opt_prefetch_batch:
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="starvla_prefetch")
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        try:
            while self.completed_steps < self.config.trainer.max_train_steps:
                t_start_data = time.perf_counter()
                batch_vla = self._get_next_batch()
                t_end_data = time.perf_counter()

                t_start_model = time.perf_counter()
                step_metrics = self._train_step(batch_vla)
                t_end_model = time.perf_counter()

                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    self.completed_steps += 1

                if self.accelerator.is_local_main_process:
                    progress_bar.set_postfix(
                        {
                            "data_times": f"{t_end_data - t_start_data:.3f}",
                            "model_times": f"{t_end_model - t_start_model:.3f}",
                        }
                    )

                if self.completed_steps % self.config.trainer.eval_interval == 0:
                    step_metrics = self.eval_action_model(step_metrics)

                step_metrics["timing/data"] = t_end_data - t_start_data
                step_metrics["timing/model"] = t_end_model - t_start_model
                self._log_metrics(step_metrics)

                if (
                    self.accelerator.sync_gradients
                    and self.completed_steps > 0
                    and self.completed_steps % self.config.trainer.save_interval == 0
                ):
                    self._save_checkpoint()

                if self.completed_steps >= self.config.trainer.max_train_steps:
                    break
        finally:
            self._shutdown_prefetch()

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict | None = None) -> float:
        """Run simple action-eval on current batch and attach score to metrics."""
        examples = self._get_next_batch()
        actions = [example["action"] for example in examples]
        output_dict = _unwrap_model(self.accelerator, self.model).predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _can_use_fused_clip_adamw(self) -> bool:
        if not self._opt_fused_clip_adamw:
            return False
        if str(self.accelerator.distributed_type) not in ("DistributedType.NO", "DistributedType.MULTI_GPU"):
            return False
        if getattr(self.accelerator, "scaler", None) is not None:
            return False
        real_opt = self.optimizer.optimizer if hasattr(self.optimizer, "optimizer") else self.optimizer
        if not isinstance(real_opt, torch.optim.AdamW):
            return False
        if not real_opt.param_groups or not all(g.get("fused", False) for g in real_opt.param_groups):
            return False
        return True

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            if not (self._opt_overlap_zero_grad and self._grads_already_cleared):
                self.optimizer.zero_grad()
            self._grads_already_cleared = False

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss

            # All main-thread RNG for this step has completed; prefetch + CPU-stage next batch
            # while the GPU executes backward + grad clip + AdamW (~280 ms).
            self._maybe_submit_prefetch()

            self.accelerator.backward(total_loss)

            fused_grad_scale = None
            triton_inv_scale = None
            real_opt = None
            if self.config.trainer.gradient_clipping is not None:
                cand_opt = self.optimizer.optimizer if hasattr(self.optimizer, "optimizer") else self.optimizer
                if (
                    self._opt_triton_adamw
                    and hasattr(cand_opt, "compute_grad_norm_and_inv_scale")
                    and str(self.accelerator.distributed_type) in ("DistributedType.NO", "DistributedType.MULTI_GPU")
                    and getattr(self.accelerator, "scaler", None) is None
                ):
                    self.accelerator.unscale_gradients()
                    triton_inv_scale = cand_opt.compute_grad_norm_and_inv_scale(
                        float(self.config.trainer.gradient_clipping)
                    )
                    if triton_inv_scale is not None:
                        real_opt = cand_opt
                    else:
                        _fast_clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
                elif self._can_use_fused_clip_adamw():
                    self.accelerator.unscale_gradients()
                    total_norm = _compute_grad_norm_gpu(self.model.parameters(), norm_type=2.0)
                    if total_norm is not None:
                        max_norm = float(self.config.trainer.gradient_clipping)
                        fused_grad_scale = ((total_norm + 1e-6) / max_norm).clamp(min=1.0).to(dtype=torch.float32)
                        real_opt = cand_opt
                    else:
                        _fast_clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
                elif (
                    self._opt_fast_clip_grad
                    and str(self.accelerator.distributed_type) in ("DistributedType.NO", "DistributedType.MULTI_GPU")
                ):
                    self.accelerator.unscale_gradients()
                    _fast_clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
                else:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            if triton_inv_scale is not None and real_opt is not None:
                real_opt._triton_inv_grad_scale = triton_inv_scale
                try:
                    self.optimizer.step()
                finally:
                    real_opt._triton_inv_grad_scale = None
            elif fused_grad_scale is not None and real_opt is not None:
                real_opt.grad_scale = fused_grad_scale
                try:
                    self.optimizer.step()
                finally:
                    real_opt.grad_scale = None
            else:
                self.optimizer.step()

            # Overlap set_to_none=True gradient release on CPU with async fused AdamW GPU kernels
            if self._opt_overlap_zero_grad and self.accelerator.sync_gradients:
                self.optimizer.zero_grad(set_to_none=True)
                self._grads_already_cleared = True

            # Only step the LR scheduler when gradients are actually synced
            # (i.e., not mid-accumulation). Without this guard the scheduler
            # runs gradient_accumulation_steps times faster than intended,
            # causing warmup to end too early and cosine decay to bottom out
            # at min_lr well before max_train_steps is reached.
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()

        return {
            "action_dit_loss": action_loss.item(),
        }


    def _materialize_qwen_moe_ep_state_dict(self, state_dict):
        raw_model = _unwrap_model(self.accelerator, self.model)
        qwen_interface = getattr(raw_model, "qwen_vl_interface", None)
        qwen_model = getattr(qwen_interface, "model", None)
        language_model = getattr(getattr(qwen_model, "model", None), "language_model", None)
        layers = getattr(language_model, "layers", None)
        if layers is None or not dist.is_initialized():
            return state_dict

        ep_layers = []
        for layer_idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            moe = getattr(mlp, "moe", None)
            ds_moe = getattr(moe, "deepspeed_moe", None)
            if ds_moe is not None and getattr(ds_moe, "ep_group", None) is not None:
                ep_layers.append((layer_idx, mlp, ds_moe))
        if not ep_layers:
            return state_dict

        materialized = state_dict
        if self.accelerator.is_main_process and state_dict is not None:
            materialized = {key: value for key, value in state_dict.items() if ".mlp.moe.deepspeed_moe." not in key}

        for layer_idx, _mlp, ds_moe in ep_layers:
            ep_group = ds_moe.ep_group
            group_rank = dist.get_rank(group=ep_group)
            group_dst = dist.get_global_rank(ep_group, 0)
            if group_dst != 0:
                continue

            local_experts = ds_moe.experts.deepspeed_experts
            group_size = dist.get_world_size(group=ep_group)
            prefix = f"qwen_vl_interface.model.model.language_model.layers.{layer_idx}.mlp."

            local_gate_up = torch.stack(
                [expert.gate_up_proj.weight.detach().transpose(0, 1).contiguous() for expert in local_experts],
                dim=0,
            )
            gate_up_parts = [torch.empty_like(local_gate_up) for _ in range(group_size)] if group_rank == 0 else None
            dist.gather(local_gate_up, gather_list=gate_up_parts, dst=group_dst, group=ep_group)
            if self.accelerator.is_main_process:
                materialized[prefix + "experts.gate_up_proj"] = torch.cat(gate_up_parts, dim=0).cpu()
            del local_gate_up, gate_up_parts

            local_down = torch.stack(
                [expert.down_proj.weight.detach().transpose(0, 1).contiguous() for expert in local_experts],
                dim=0,
            )
            down_parts = [torch.empty_like(local_down) for _ in range(group_size)] if group_rank == 0 else None
            dist.gather(local_down, gather_list=down_parts, dst=group_dst, group=ep_group)
            if self.accelerator.is_main_process:
                materialized[prefix + "experts.down_proj"] = torch.cat(down_parts, dim=0).cpu()
                materialized[prefix + "gate.weight"] = ds_moe.gate.wg.weight.detach().cpu().clone()
            del local_down, down_parts

        if self.accelerator.is_main_process:
            logger.info("Materialized full Qwen3-VL-MoE expert weights from DeepSpeed EP shards")
        return materialized

    def _finalize_training(self):
        """Training end processing."""
        state_dict = _get_state_dict(self.accelerator, self.model)
        state_dict = self._materialize_qwen_moe_ep_state_dict(state_dict)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            if isinstance(self.config, AccessTrackedConfig):
                self.config.save_accessed_config(Path(self.config.output_dir) / "config.yaml", use_original_values=False)
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    if getattr(accelerator, "is_fsdp2", False):
        set_seed(cfg.seed)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--speed_preset",
        "--speed-preset",
        dest="speed_preset",
        type=str,
        default=None,
        help="Optional opt-in speed preset file (e.g. presets/fast.env or presets/fast_lossless_n1.env; 'null' disables STARVLA_PRESET).",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_tighten.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
