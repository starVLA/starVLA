"""Serve HUMANO GR00T N1.7 through starVLA WebSocket or managed HUMANO HTTP.

Suite and ID/OOD selection belong to the evaluator, not the policy server.
From the starVLA checkout, with its environment active and absolute paths set:

    SUITE=advanced
    SPLIT=id
    # Other suites: basic, condition, goal, long, movement, object, spatial.
    # OOD: change SPLIT to ood/background, ood/camera, ood/distractor,
    # ood/language, ood/lighting, ood/robot_initial or ood/sensor_noise.
    # Keep the SAME suite checkpoint when switching ID to OOD.
    export STARVLA_PYTHON=$(python -c 'import sys; print(sys.executable)')
    export PYTHONPATH="$PWD:$HUMANO_ROOT/src"
    export GR00T_BACKBONE_PATH=/absolute/path/to/Cosmos-Reason2-2B
    export HUMANO_EVAL_INSTRUCTION_SOURCE=data MUJOCO_GL=egl
    "$HUMANO_ROOT/.venv/bin/python" "$HUMANO_ROOT/scripts/run/launch_evaluation.py" \
        --policy remote --server-module examples.simBenchmarks.HUMANO.eval_files.serve_policy \
        --server-python "$STARVLA_PYTHON" --server-host 127.0.0.1 \
        --run-dir "$CHECKPOINT_ROOT/$SUITE/gr00t-starvla" \
        --suite-config "$HUMANO_ROOT/configs/suites/$SUITE.json" \
        --data-root "$HUMANO_ROOT/data/eval/$SPLIT" \
        --eval-dir "$EVAL_ROOT/$SPLIT/$SUITE/seed42" \
        --num-episodes 25 --seed 42 --gpu-ids 0,0 \
        --sim-mode mujoco_isaac --fast --headless --no-save-video

Set HUMANO_ROOT, CHECKPOINT_ROOT and EVAL_ROOT to absolute paths first; install
all selected suite task ZIPs, including their bindings. Repeat with --seed 43
and a fresh seed43 output directory. GPU IDs 0,0 share a card; 0,1 use two cards.
Do not override --max-episode-steps for suite runs: each task uses its own budget.
To evaluate the full dataset, repeat for all eight SUITE values with their own
checkpoints. The recipe README provides the sequential loop and result aggregation.
Single-task --data-dir/--env-id evaluation is for smoke/debug only.
"""

import argparse
import json
import logging
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from deployment.model_server.policy_wrapper import PolicyServerWrapper


class HumanoPolicy:
    """Translate HUMANO observations into the starVLA CosmosGR00T framework."""

    def __init__(self, checkpoint: Path, device: str, backbone_path=None):
        self.device = torch.device(device)
        checkpoint = Path(checkpoint)
        for filename in ("pytorch_model.pt", "model.safetensors"):
            exported = checkpoint / "final_model" / filename
            if exported.is_file():
                checkpoint = exported
                break
        overrides = [f"framework.qwenvl.base_vlm={json.dumps(str(backbone_path))}"] if backbone_path else None
        self.wrapper = PolicyServerWrapper(str(checkpoint), device=device, use_bf16=True, config_overrides=overrides)
        self.processor = self.wrapper.get_norm_processor()

    def reset(self):
        """HUMANO owns chunk execution; this policy has no episode memory."""

    def predict(self, observation):
        rgb = np.asarray(observation["image"]["ego_view"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB, received {rgb.shape}")
        if np.issubdtype(rgb.dtype, np.floating) and rgb.max() <= 1:
            rgb = np.clip(rgb * 255, 0, 255)
        state = {
            key: torch.as_tensor(observation["state"][key.split(".", 1)[1]], dtype=torch.float32)
            for key in self.processor.state_keys
        }
        state = self.processor.transform.apply(state)
        example = {
            "image": [rgb.astype(np.uint8, copy=False)],
            "state": torch.cat([state[key] for key in self.processor.state_keys], dim=-1).numpy(),
            "lang": observation["instruction"],
        }
        seed = observation.get("inference_seed")
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices) if seed is not None else nullcontext():
            if seed is not None:
                torch.manual_seed(seed)
            actions = self.wrapper.predict_action([example])["actions"][0]
        expected = (self.wrapper.metadata["action_chunk_size"], sum(self.processor.action_key_dims.values()))
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite {expected} actions, received {actions.shape}")
        return actions

    def predict_action(self, observation=None, reset=False):
        if reset:
            self.reset()
            return {}
        return {"actions": self.predict(observation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--run-dir", required=True, type=Path)
    parser.add_argument("--backbone-path", default=os.getenv("GR00T_BACKBONE_PATH"))
    parser.add_argument("--policy", choices=["remote"], help="Use HTTP for a job managed by the HUMANO launcher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = HumanoPolicy(args.checkpoint, args.device, args.backbone_path)
    if args.policy == "remote":
        from humano.policy.server import serve

        serve(policy, host=args.host, port=args.port)
        return
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

    metadata = {
        "model_type": "CosmosGR00T",
        "variant": "n1.7",
        "embodiment": "unitree_g1_sonic",
        "action_chunk_size": 40,
    }
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
