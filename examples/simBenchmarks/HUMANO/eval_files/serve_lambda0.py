"""Serve λ₀ with HUMANO's managed HTTP protocol in a separate model environment."""

import argparse
import os

import numpy as np

STATE_PARTS = (
    ("left_leg", 6),
    ("right_leg", 6),
    ("waist", 3),
    ("left_arm", 7),
    ("left_hand", 7),
    ("right_arm", 7),
    ("right_hand", 7),
    ("projected_gravity", 3),
)


def pack_state(state):
    parts = []
    for key, width in STATE_PARTS:
        value = np.asarray(state[key], dtype=np.float32)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"Expected finite state.{key} with shape ({width},)")
        parts.append(value)
    return np.concatenate(parts)


class HumanoLambda0Policy:
    def __init__(self, checkpoint=None, *, policy=None, **kwargs):
        if policy is None:
            from examples.modelExtensions.OpenLambda.lambda0_bridge import Lambda0Policy

            policy = Lambda0Policy(checkpoint, action_space_id=5, **kwargs)
        self.policy = policy

    def reset(self):
        self.policy.reset()

    def predict(self, observation):
        actions = self.policy.predict(
            observation["image"]["ego_view"],
            pack_state(observation["state"]),
            observation["instruction"],
            inference_seed=observation.get("inference_seed"),
        )
        if actions.shape != (50, 78) or not np.isfinite(actions).all():
            raise ValueError("Lambda0 must produce finite (50, 78) actions before HUMANO truncation")
        return np.ascontiguousarray(actions[:40], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--run-dir", required=True)
    parser.add_argument("--dataset", default=os.getenv("LAMBDA0_DATASET"))
    parser.add_argument("--suite", default=os.getenv("LAMBDA0_SUITE"))
    parser.add_argument("--embodiment-id", type=int, default=os.getenv("LAMBDA0_EMBODIMENT_ID"))
    parser.add_argument("--policy", choices=["remote"], default="remote")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Set --dataset or LAMBDA0_DATASET to the checkpoint's data_bundle dataset key")
    from humano.policy.server import serve

    policy = HumanoLambda0Policy(
        args.checkpoint,
        dataset=args.dataset,
        device=args.device,
        dtype=args.dtype,
        inference_steps=args.inference_steps,
        seed=args.seed,
        embodiment_id=args.embodiment_id,
    )
    if args.suite:
        from examples.modelExtensions.OpenLambda.lambda0_bridge import read_bundle, validate_shared_normalization

        bundle = policy.policy.bundle
        _, manifest = read_bundle(bundle)
        names = [name for name in manifest["datasets"] if name.startswith(f"humano_{args.suite}__")]
        validate_shared_normalization(bundle, args.dataset, names, 5, embodiment_id=args.embodiment_id)
    serve(policy, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
