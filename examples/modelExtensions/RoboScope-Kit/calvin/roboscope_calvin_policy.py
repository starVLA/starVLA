# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""RoboScope Kit Policy adapter for StarVLA CALVIN evaluation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from roboscope_kit import ActionChunk, BenchmarkName, Observation, Policy, PolicyCapabilities, SessionContext, run

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.model_server.tools.image_tools import resize_with_pad  # noqa: E402

IMAGE_KEYS = ("images.static", "images.gripper")
IMAGE_SIZE = 224


class StarVLACalvinPolicy(Policy):
    def __init__(
        self,
        *,
        device: str = "cuda",
        use_bf16: bool = True,
        unnorm_key: str | None = None,
        config_overrides: Sequence[str] = (),
    ) -> None:
        self.device = device
        self.use_bf16 = use_bf16
        self.unnorm_key = unnorm_key
        self.config_overrides = list(config_overrides)
        self.wrapper: Any = None
        self.chunk_size: int = 1

    def load(self, context: SessionContext) -> PolicyCapabilities:
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        self.wrapper = PolicyServerWrapper(
            ckpt_path=context.checkpoint_path,
            device=self.device,
            use_bf16=self.use_bf16,
            unnorm_key=self.unnorm_key,
            config_overrides=self.config_overrides,
        )
        self.chunk_size = int(self.wrapper.metadata["action_chunk_size"])
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.CALVIN,),
            required_features=(*IMAGE_KEYS, "language.instruction"),
            supported_action_chunk_sizes=(self.chunk_size,),
            action_representations={BenchmarkName.CALVIN: context.benchmark.default_action_representation},
        )

    def act(self, observation: Observation) -> ActionChunk:
        features = observation.features
        # Same preprocessing as eval_calvin.py: static (200x200) and gripper (84x84) views -> 224x224.
        images = [resize_with_pad(np.asarray(features[k]), IMAGE_SIZE, IMAGE_SIZE) for k in IMAGE_KEYS]
        response = self.wrapper.predict_action(
            examples=[{"image": images, "lang": str(features["language.instruction"])}],
            unnorm_key=self.unnorm_key,
            do_sample=False,
            use_ddim=True,
            num_ddim_steps=10,
        )
        actions = np.asarray(response["actions"][0], dtype=np.float32)[: self.chunk_size].copy()
        # CALVIN gripper command, as in eval_calvin.py: +1 opens, -1 closes.
        actions[:, 6] = np.where(actions[:, 6] > 0, 1.0, -1.0)
        return ActionChunk(np.ascontiguousarray(actions, dtype=np.float32))


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    # Released StarVLA checkpoints often reference relative base_vlm paths under the repo root.
    os.chdir(REPO_ROOT)
    parser = argparse.ArgumentParser(description="RoboScope Kit Policy server for StarVLA on CALVIN.")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 model casting.")
    parser.add_argument("--unnorm-key", default=None, help="Dataset stats key for action un-normalization.")
    parser.add_argument("--config-override", action="append", default=[], help="Repeatable OmegaConf dotlist override.")
    args = parser.parse_args(argv)
    run(
        StarVLACalvinPolicy(use_bf16=not args.no_bf16, unnorm_key=args.unnorm_key, config_overrides=args.config_override)
    )


if __name__ == "__main__":
    main()
