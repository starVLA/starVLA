"""Load converted CosmosGR00T weights through starVLA's standard loader.

This script can accompany checkpoints on Hugging Face. Install the documented
starVLA revision in the active Python environment before running it.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Standard weight file or converted run directory")
    parser.add_argument("--backbone-path", default=os.getenv("GR00T_BACKBONE_PATH"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--show-contract", action="store_true", help="Print input/output field names and dimensions")
    args = parser.parse_args()

    from deployment.model_server.policy_norm_processor import PolicyNormProcessor
    from starVLA.model.framework.base_framework import baseframework

    checkpoint = Path(args.checkpoint)
    for filename in ("pytorch_model.pt", "model.safetensors"):
        weight = checkpoint / "final_model" / filename
        if weight.is_file():
            checkpoint = weight
            break
    if not checkpoint.is_file():
        parser.error("Expected converted starVLA weights; convert native directories first")
    overrides = [f"framework.qwenvl.base_vlm={json.dumps(args.backbone_path)}"] if args.backbone_path else None
    model = baseframework.from_pretrained(checkpoint, config_overrides=overrides).to(args.device).eval()
    action_config = model.config.framework.action_model
    horizon = action_config.get("data_action_horizon", action_config.action_horizon)
    result = {"loaded_tensors": len(model.state_dict()), "action_horizon": horizon}
    if args.show_contract:
        processor = PolicyNormProcessor(str(checkpoint))
        result["contract"] = {
            "state_keys": processor.state_keys,
            "state_dim": sum(processor.state_key_dims.values()),
            "action_keys": processor.action_keys,
            "action_shape": [horizon, sum(processor.action_key_dims.values())],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
