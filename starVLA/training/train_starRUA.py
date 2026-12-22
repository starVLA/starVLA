"""Train StarRUA to predict assistant turns in agentic robot rollouts."""

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

from omegaconf import OmegaConf


def build_accelerator(trainer_cfg):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, DistributedType, GradientAccumulationPlugin

    if trainer_cfg.get("is_resume", False):
        raise ValueError(
            "StarRUA saves HF weights and processor. Use a saved directory as framework.qwenvl.base_vlm "
            "to start a new run."
        )
    steps = trainer_cfg.get("gradient_accumulation_steps", 1)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    precision = trainer_cfg.get("mixed_precision", "bf16")
    if precision is False:  # YAML parses an unquoted "no" as false.
        precision = "no"
    if precision not in {"no", "bf16"}:
        raise ValueError("StarRUA supports bf16 or no mixed precision")

    # Text-only microbatches can skip the vision tower on just one rank.
    accelerator = Accelerator(
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=steps, sync_with_dataloader=False),
        mixed_precision=precision,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if accelerator.distributed_type not in {DistributedType.NO, DistributedType.MULTI_CPU, DistributedType.MULTI_GPU}:
        raise ValueError("StarRUA currently supports single-process and DDP launches on CPU or CUDA")
    return accelerator


def load_backbone(cfg):
    from starVLA.model.modules.vlm import get_vlm_model

    interface = get_vlm_model(cfg)
    model = interface.model
    if cfg.trainer.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, interface.processor


def prepare_distributed(accelerator, model, optimizer, dataloader):
    model, optimizer = accelerator.prepare(model, optimizer)
    # Keep the accumulation window on the host and transfer one microbatch at a time.
    dataloader = accelerator.prepare_data_loader(dataloader, device_placement=False)
    return model, optimizer, dataloader


def train_update(model, optimizer, lr_scheduler, accelerator, batches, trainer_cfg):
    """Make one update weighted by the number of supervised next tokens across ranks."""
    import torch
    from accelerate.utils import send_to_device

    target_count = sum(batch["labels"][:, 1:].ne(-100).sum() for batch in batches)
    input_count = sum(batch["attention_mask"].sum() for batch in batches)
    counts = torch.stack((target_count, input_count)).to(accelerator.device)
    total_targets, total_inputs = accelerator.reduce(counts, reduction="sum").tolist()
    if total_targets == 0:
        raise ValueError("The StarRUA accumulation window contains no supervised next tokens")

    loss_sum = torch.zeros((), dtype=torch.float32, device=accelerator.device)
    steps = accelerator.gradient_accumulation_steps
    optimizer.zero_grad()
    for batch in batches:
        with accelerator.accumulate(model):
            with accelerator.autocast():
                # HF sums the microbatch CE and divides by the shared target count.
                local_loss = model(
                    **send_to_device(batch, accelerator.device), use_cache=False, num_items_in_batch=total_targets
                ).loss
            loss_sum += local_loss.detach()
            # Undo DDP rank averaging and Accelerate's accumulation divisor.
            accelerator.backward(local_loss * accelerator.num_processes * steps * trainer_cfg.loss_scale.vlm)

    if trainer_cfg.gradient_clipping is not None:
        accelerator.clip_grad_norm_(model.parameters(), trainer_cfg.gradient_clipping)
    optimizer.step()
    lr_scheduler.step()
    return {
        "vlm_loss": accelerator.reduce(loss_sum, reduction="sum").item(),
        "input_tokens": total_inputs,
        "supervised_tokens": total_targets,
    }


def _save_model(accelerator, model, processor, output_dir):
    backbone = accelerator.unwrap_model(model)
    backbone.save_pretrained(output_dir, state_dict=accelerator.get_state_dict(model))
    processor.save_pretrained(output_dir)


def train(cfg, accelerator, model, processor, dataloader, optimizer, lr_scheduler):
    import wandb
    from accelerate.logging import get_logger
    from tqdm import tqdm

    from starVLA.training.trainer_utils.trainer_tools import TrainerUtils

    logger = get_logger(__name__)
    trainer_cfg = cfg.trainer
    output_dir = Path(cfg.output_dir)
    batches_per_epoch = len(dataloader)
    if not batches_per_epoch:
        raise ValueError("The StarRUA dataloader is empty")

    steps_per_update = accelerator.gradient_accumulation_steps
    accelerator.print(f"StarRUA trains for {trainer_cfg.max_train_steps} updates "
                      f"with {steps_per_update} microbatches per update on each of {accelerator.num_processes} ranks.")
    # HF loads in eval mode. Qwen applies activation checkpointing only in train mode.
    model.train()
    epoch = 0
    batches = iter(dataloader)
    updates = range(1, trainer_cfg.max_train_steps + 1)
    for step in tqdm(updates, disable=not accelerator.is_local_main_process):
        window = []
        for _ in range(steps_per_update):
            try:
                window.append(next(batches))
            except StopIteration:
                batches, epoch = TrainerUtils._reset_dataloader(dataloader, epoch)
                window.append(next(batches))

        metrics = train_update(model, optimizer, lr_scheduler, accelerator, window, trainer_cfg)
        if accelerator.is_main_process and step % trainer_cfg.logging_frequency == 0:
            for group, lr in zip(optimizer.param_groups, lr_scheduler.get_last_lr()):
                metrics[f"learning_rate/{group['name']}"] = lr
            metrics["epoch"] = round(step * steps_per_update / batches_per_epoch, 2)
            wandb.log(metrics, step=step)
            logger.info(f"Step {step}, Metrics: {metrics}")

        if step % trainer_cfg.save_interval == 0:
            if accelerator.is_main_process:
                _save_model(accelerator, model, processor, output_dir / "checkpoints" / f"steps_{step}")
                with (output_dir / "summary.jsonl").open("a") as summary:
                    summary.write(json.dumps({"steps": step}) + "\n")
                cfg.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        _save_model(accelerator, model, processor, output_dir / "final_model")
        cfg.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
        logger.info(f"Training complete. Final model saved at {output_dir / 'final_model'}")
    accelerator.wait_for_everyone()


def run_accelerator(cfg):
    """Run the native Accelerate training loop with a resolved StarRUA configuration."""
    import wandb
    from accelerate.utils import set_seed

    from starVLA.dataloader import build_dataloader
    from starVLA.training.trainer_utils.config_tracker import wrap_config
    from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, setup_optimizer_and_scheduler

    cfg = wrap_config(cfg)
    if cfg.framework.name != "StarRUA":
        raise ValueError("Set framework.name to StarRUA for the StarRUA training entry point")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    accelerator = build_accelerator(cfg.trainer)
    accelerator.print(accelerator.state)
    run = None
    try:
        set_seed(cfg.get("seed", 3047) + accelerator.process_index)
        output_dir = Path(cfg.run_root_dir) / cfg.run_id
        cfg.output_dir = str(output_dir)
        if accelerator.is_main_process:
            (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg.unwrap(), output_dir / "config.full.yaml", resolve=True)
            cfg.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
        accelerator.wait_for_everyone()

        model, processor = load_backbone(cfg)
        if checkpoint := cfg.trainer.get("pretrained_checkpoint"):
            model = TrainerUtils.load_pretrained_backbones(model, checkpoint, cfg.trainer.get("reload_modules"))
        model = TrainerUtils.freeze_backbones(model, cfg.trainer.get("freeze_modules"))
        TrainerUtils.print_trainable_parameters(model)
        dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vlm_data.dataset_py)
        optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=model, cfg=cfg)

        accelerator.dataloader_config.dispatch_batches = False
        model, optimizer, dataloader = prepare_distributed(accelerator, model, optimizer, dataloader)
        if accelerator.is_main_process:
            run = wandb.init(
                name=cfg.run_id, dir=str(output_dir / "wandb"), project=cfg.wandb_project,
                entity=cfg.wandb_entity, group="vla-train",
            )
        train(cfg, accelerator, model, processor, dataloader, optimizer, lr_scheduler)
    finally:
        if run is not None:
            run.finish()
        accelerator.end_training()


def run_verl(recipe_path, overrides):
    try:
        from verl.trainer.sft_trainer import main as verl_main
    except ModuleNotFoundError as exc:
        if exc.name != "verl":
            raise
        raise SystemExit(
            "This recipe requires verl. Install it with "
            "bash starRUA/train_files/verl/install.sh"
        ) from exc

    # Hydra reads sys.argv to compose defaults, apply overrides and configure its run directory.
    original_argv = sys.argv
    sys.argv = [
        original_argv[0], "--config-path", str(recipe_path.parent), "--config-name", recipe_path.stem, *overrides
    ]
    try:
        verl_main()
    finally:
        sys.argv = original_argv


def native_dotlist(arguments, parser):
    """Accept key=value as well as StarVLA's existing --key value and --flag options."""
    tokens = deque(arguments)
    overrides = []
    while tokens:
        token = tokens.popleft()
        if token.partition("=")[0] in {"--cfg", "-c", "--resolve"}:
            parser.error("Hydra config inspection requires a verl recipe")
        if token.startswith("--"):
            token = token[2:]
            if "=" not in token:
                value = tokens.popleft() if tokens and not tokens[0].startswith("--") else "true"
                token = f"{token}={value}"
        elif "=" not in token or token.startswith("-"):
            parser.error(f"Invalid native override {token!r}. Use key=value or --key value.")
        overrides.append(token)
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config_yaml", required=True, help="Path to the recipe that selects the SFT backend")
    args, overrides = parser.parse_known_args()
    for token in overrides:
        option, equals, _ = token.partition("=")
        backend_override = (equals or token.startswith("~")) and option.lstrip("+~") == "backend"
        if backend_override or option in {"--backend", "--config-path", "-cp", "--config-name", "-cn"}:
            parser.error("Select the backend and its recipe with --config_yaml")

    cfg = OmegaConf.load(args.config_yaml)
    if not OmegaConf.is_dict(cfg):
        parser.error("Expected a YAML mapping with a StarRUA training recipe")

    # Native recipes predate the backend field.
    backend = cfg.get("backend", "accelerate")
    if backend == "verl":
        run_verl(Path(args.config_yaml).resolve(), overrides)
    elif backend == "qwen4_fsdp2":
        from starRUA.train_files.qwen4.trainer import train as train_qwen4

        OmegaConf.set_struct(cfg, True)
        train_qwen4(OmegaConf.merge(cfg, OmegaConf.from_dotlist(native_dotlist(overrides, parser))))
    elif backend == "accelerate":
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(native_dotlist(overrides, parser)))
        cfg.config_yaml = args.config_yaml
        run_accelerator(cfg)
    else:
        parser.error(f"Unknown recipe backend {backend!r}. Choose 'accelerate' or 'verl'.")


if __name__ == "__main__":
    main()
