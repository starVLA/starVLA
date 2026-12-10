# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""RoboScope Kit Policy adapter for StarVLA on RoboDojo (ARX X5, absolute joint actions)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2 as cv
import numpy as np
from roboscope_kit import ActionChunk, BenchmarkName, Observation, Policy, PolicyCapabilities, SessionContext, run

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_KEYS = ("images.head", "images.left_wrist", "images.right_wrist")
STATE_KEY = "state.joints"
DEFAULT_EXECUTE_HORIZON = 16


class StarVLARoboDojoPolicy(Policy):
    def __init__(
        self,
        *,
        device: str = "cuda",
        use_bf16: bool = True,
        unnorm_key: str | None = "arx_x5",
        execute_horizon: int = DEFAULT_EXECUTE_HORIZON,
        config_overrides: Sequence[str] = (),
    ) -> None:
        self.device = device
        self.use_bf16 = use_bf16
        self.unnorm_key = unnorm_key
        self.execute_horizon = execute_horizon
        self.config_overrides = list(config_overrides)
        self.wrapper: Any = None
        self.norm: Any = None

    def load(self, context: SessionContext) -> PolicyCapabilities:
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        self.wrapper = PolicyServerWrapper(
            ckpt_path=context.checkpoint_path,
            device=self.device,
            use_bf16=self.use_bf16,
            unnorm_key=self.unnorm_key,
            config_overrides=self.config_overrides,
        )
        action_horizon = int(self.wrapper.metadata["action_chunk_size"])
        if not 1 <= self.execute_horizon <= action_horizon:
            raise ValueError(f"execute_horizon={self.execute_horizon} must be in [1, {action_horizon}].")
        self.norm = self.wrapper.get_norm_processor(self.unnorm_key)
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.ROBODOJO,),
            required_features=(*IMAGE_KEYS, STATE_KEY, "language.instruction"),
            supported_action_chunk_sizes=(self.execute_horizon,),
            action_representations={BenchmarkName.ROBODOJO: context.benchmark.default_action_representation},
            observation_strides={BenchmarkName.ROBODOJO: self.execute_horizon},
        )

    def normalize_state(self, joints: np.ndarray) -> np.ndarray:
        """Normalize the raw 14D ARX X5 joint state with the checkpoint's training-time q99 transform."""
        state = np.array(joints, dtype=np.float32, copy=True).reshape(1, -1)
        data, cursor = {}, 0
        for key in self.norm.state_keys:
            dim = self.norm.state_key_dims[key]
            data[key] = state[:, cursor : cursor + dim]
            cursor += dim
        if cursor != state.shape[-1]:
            raise ValueError(f"{STATE_KEY} has {state.shape[-1]} values; the checkpoint expects {cursor}.")
        out = self.norm.transform.apply(data)
        parts = []
        for key in self.norm.state_keys:
            value = out[key]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            parts.append(np.asarray(value, dtype=np.float32))
        return np.concatenate(parts, axis=-1)

    def act(self, observation: Observation) -> ActionChunk:
        features = observation.features
        images = [cv.resize(np.asarray(features[k]), (224, 224), interpolation=cv.INTER_AREA) for k in IMAGE_KEYS]
        example = {
            "lang": str(features["language.instruction"]),
            "image": images,
            "state": self.normalize_state(features[STATE_KEY]),
        }
        response = self.wrapper.predict_action(
            examples=[example],
            unnorm_key=self.unnorm_key,
            do_sample=False,
            use_ddim=True,
            num_ddim_steps=10,
        )
        # Predict 50 actions and execute the first 16 before replanning, as XPolicyLab's StarVLA client does.
        actions = np.asarray(response["actions"][0], dtype=np.float32)[: self.execute_horizon]
        return ActionChunk(np.ascontiguousarray(actions, dtype=np.float32))


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    # Released StarVLA checkpoints often reference relative base_vlm paths under the repo root.
    os.chdir(REPO_ROOT)
    parser = argparse.ArgumentParser(description="RoboScope Kit Policy server for StarVLA on RoboDojo.")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 model casting.")
    parser.add_argument("--unnorm-key", default="arx_x5", help="Dataset stats key for state/action normalization.")
    parser.add_argument(
        "--execute-horizon",
        type=int,
        default=DEFAULT_EXECUTE_HORIZON,
        help="Actions executed from each predicted chunk before replanning.",
    )
    parser.add_argument("--config-override", action="append", default=[], help="Repeatable OmegaConf dotlist override.")
    args = parser.parse_args(argv)
    run(
        StarVLARoboDojoPolicy(
            use_bf16=not args.no_bf16,
            unnorm_key=args.unnorm_key,
            execute_horizon=args.execute_horizon,
            config_overrides=args.config_override,
        )
    )


if __name__ == "__main__":
    main()
