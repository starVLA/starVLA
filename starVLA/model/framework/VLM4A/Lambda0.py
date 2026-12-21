"""Native starVLA trainer interface backed by the unmodified optional λ₀ package."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch

from examples.modelExtensions.OpenLambda.lambda0_bridge import (
    SIM_SPACES,
    encode_examples,
    load_native,
    training_datasets,
    validate_policy_contract,
)
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.tools import FRAMEWORK_REGISTRY


@dataclass
class Lambda0DefaultConfig:
    """Framework defaults; YAML overrides them and the bundle fixes dimensions."""

    name: str = "Lambda0"
    module: str = "starVLA.model.framework.VLM4A.Lambda0"
    lambda0: dict = field(
        default_factory=lambda: {
            "checkpoint": None,  # Required native checkpoint with the target action space.
            "inference_steps": 10,
            "gradient_checkpointing": True,
            "freeze_vlm": False,
            "noise_samples": 1,
            "rtc_max_delay": 0,
            "rtc_no_prefix_probability": 0.5,
        }
    )
    action_model: dict = field(
        default_factory=lambda: {
            "action_horizon": 50,
            "action_dim": None,  # Inferred from the selected training datasets.
            "state_dim": None,
        }
    )


@FRAMEWORK_REGISTRY.register("Lambda0")
class Lambda0Framework(baseframework):
    """Expose upstream loss and normalized actions through starVLA's interface."""

    def __init__(self, config):
        super().__init__()
        self.config = merge_framework_config(Lambda0DefaultConfig, config)
        options = self.config.framework.lambda0
        if not options.checkpoint:
            raise ValueError("Set framework.lambda0.checkpoint to a native Lambda0 checkpoint")
        self.bundle, datasets, space = training_datasets(self.config.datasets.vla_data)
        _, state_dim, action_dim, _ = SIM_SPACES[space]
        dimensions = self.config.framework.action_model
        for key, expected in {"action_horizon": 50, "action_dim": action_dim, "state_dim": state_dim}.items():
            configured = dimensions.get(key)
            if configured is not None and configured != expected:
                raise ValueError(f"framework.action_model.{key} must be {expected} for this bundle, got {configured}")
            dimensions[key] = expected
        self.action_horizon = dimensions.action_horizon
        self.inference_steps = int(options.inference_steps)
        if self.inference_steps <= 0:
            raise ValueError("inference_steps must be positive")
        self.training_options = {
            "action_expert_noise_samples": int(options.noise_samples),
            "rtc_max_delay": int(options.rtc_max_delay),
            "rtc_no_prefix_probability": float(options.rtc_no_prefix_probability),
        }
        self.policy, self.processor = load_native(options.checkpoint)
        for metadata in datasets.values():
            validate_policy_contract(self.policy, space, metadata["embodiment_id"])
        if options.freeze_vlm:
            self.policy.freeze_vlm_backbone()
        if options.gradient_checkpointing:
            self.policy.gradient_checkpointing_enable()

    def forward(self, examples, **kwargs):
        # generate_actions switches the upstream model to eval; restore training
        # before the next step (including a deliberately frozen backbone).
        self.policy.train(self.training)
        inputs = encode_examples(self.policy, self.processor, examples, training=True)
        result = self.policy(**inputs, **self.training_options)
        return {"action_loss": result["loss"]}

    @torch.no_grad()
    def predict_action(self, examples, *, generator=None, steps=None, use_ddim=None, num_ddim_steps=None, **kwargs):
        # The generic trainer supplies legacy DDIM arguments. They do not control
        # λ₀'s velocity-flow sampler; only the explicit `steps` option does.
        if kwargs:
            raise TypeError(f"Unsupported Lambda0 inference options: {sorted(kwargs)}")
        steps = self.inference_steps if steps is None else int(steps)
        if steps <= 0:
            raise ValueError("steps must be positive")
        inputs = encode_examples(self.policy, self.processor, examples, training=False)
        was_training = self.policy.training
        parameter = next(self.policy.parameters())
        context = (
            torch.autocast("cuda", dtype=parameter.dtype)
            if parameter.is_cuda and parameter.dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        try:
            with context:
                actions = self.policy.generate_actions(**inputs, steps=steps, generator=generator)
            return {"normalized_actions": actions.float().cpu().numpy()}
        finally:
            self.policy.train(was_training)

    def save_training_artifacts(self, run_dir):
        from examples.modelExtensions.OpenLambda.lambda0_checkpoint import save_assets

        save_assets(
            self.policy,
            self.processor,
            self.bundle,
            Path(run_dir) / "lambda0_assets",
            resume=self.config.trainer.get("is_resume", False),
        )
