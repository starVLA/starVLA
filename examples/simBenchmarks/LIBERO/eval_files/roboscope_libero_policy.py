# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""RoboScope Kit Policy adapter for StarVLA LIBERO evaluation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from roboscope_kit import ActionChunk, BenchmarkName, Observation, Policy, PolicyCapabilities, SessionContext, run

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class StarVLALiberoPolicy(Policy):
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
            supported_benchmarks=(BenchmarkName.LIBERO,),
            required_features=("images.primary", "images.wrist", "language.instruction"),
            supported_action_chunk_sizes=(self.chunk_size,),
            action_representations={BenchmarkName.LIBERO: context.benchmark.default_action_representation},
        )

    def act(self, observation: Observation) -> ActionChunk:
        images = []
        for key in ("images.primary", "images.wrist"):
            arr = np.asarray(observation.features[key])
            if arr.shape[:2] != (224, 224):
                arr = np.asarray(Image.fromarray(arr).resize((224, 224), Image.BILINEAR))
            images.append(arr)
        response = self.wrapper.predict_action(
            examples=[{"image": images, "lang": str(observation.features["language.instruction"])}],
            unnorm_key=self.unnorm_key,
            do_sample=False,
            use_ddim=True,
            num_ddim_steps=10,
        )
        actions = np.asarray(response["actions"][0], dtype=np.float32)[: self.chunk_size].copy()
        actions[:, 6] = np.where(actions[:, 6] > 0.5, -1.0, 1.0)
        return ActionChunk(np.ascontiguousarray(actions, dtype=np.float32))


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    # Released StarVLA checkpoints often reference relative base_vlm paths under the repo root.
    os.chdir(REPO_ROOT)
    parser = argparse.ArgumentParser(description="RoboScope Kit Policy server for StarVLA on LIBERO.")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 model casting.")
    parser.add_argument("--unnorm-key", default=None, help="Dataset stats key for action un-normalization.")
    parser.add_argument("--config-override", action="append", default=[], help="Repeatable OmegaConf dotlist override.")
    args = parser.parse_args(argv)
    run(
        StarVLALiberoPolicy(use_bf16=not args.no_bf16, unnorm_key=args.unnorm_key, config_overrides=args.config_override)
    )


if __name__ == "__main__":
    main()
