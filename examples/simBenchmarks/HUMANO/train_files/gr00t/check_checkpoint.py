"""Load a converted CosmosGR00T checkpoint and predict a real task sample."""

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from examples.simBenchmarks.HUMANO.eval_files.serve_policy import HumanoPolicy
from examples.simBenchmarks.HUMANO.train_files.data_registry.data_config import HumanoDataConfig, HumanoDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--backbone-path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check-forward",
        action="store_true",
        help="Check differentiable training loss without backward or optimizer steps",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int)
    args = parser.parse_args()
    policy = HumanoPolicy(args.checkpoint, args.device, args.backbone_path)
    model = policy.wrapper._framework
    data = HumanoDataConfig()
    dataset_args = {
        "dataset_path": args.dataset,
        "modality_configs": data.modality_config(),
        "embodiment_tag": data.embodiment_tag,
        "transforms": data.transform(),
        "video_backend": "torchvision_av",
    }
    raw_dataset = HumanoDataset(
        **dataset_args,
        data_cfg=OmegaConf.create(
            {"include_state": True, "state_action_dtype": "float32", "drop_incomplete_action_chunks": True}
        ),
    )
    example = raw_dataset[0]
    if args.check_forward:
        training_dataset = HumanoDataset(**dataset_args, data_cfg=model.config.datasets.vla_data)
        model.train()
        loss = model.compute_loss("vla", [training_dataset[0]])["action_loss"]
        if loss.ndim != 0 or not torch.isfinite(loss) or not loss.requires_grad:
            raise AssertionError("Expected finite differentiable scalar training loss")
        print(f"Training forward only: loss={loss.detach().item()}, requires_grad={loss.requires_grad}")
        del loss
        model.eval()
    state = np.asarray(example["state"]).reshape(-1)
    named, cursor = {}, 0
    for key in policy.processor.state_keys:
        dim = policy.processor.state_key_dims[key]
        named[key.removeprefix("state.")] = state[cursor : cursor + dim]
        cursor += dim
    observation = {
        "image": {"ego_view": example["image"][0]},
        "state": named,
        "instruction": example["lang"],
        "inference_seed": args.seed,
    }
    actions = policy.predict(observation)
    if actions.shape != (40, 78) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid action chunk: {actions.shape}")
    print(f"Loaded {len(model.state_dict())} tensors; finite float32 actions {actions.shape}")
    if args.server_port is not None:
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        client = WebsocketClientPolicy(args.server_host, args.server_port)
        try:
            response = client.predict_action({"observation": observation})
        finally:
            client.close()
        if not response["ok"]:
            raise RuntimeError(response["error"])
        served = np.asarray(response["data"]["actions"])
        if not np.allclose(served, actions, rtol=1e-5, atol=1e-6):
            raise AssertionError(f"Server mismatch: max error {np.max(np.abs(served-actions))}")
        print("Direct policy and WebSocket outputs agree")


if __name__ == "__main__":
    main()
