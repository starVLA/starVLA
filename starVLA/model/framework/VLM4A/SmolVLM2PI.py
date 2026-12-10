# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""
SmolVLM2-PI Framework
A direct port of QwenPI to the SmolVLM2 backbones
(`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `SmolVLM2-2.2B-Instruct`, ...).

The actual VLM swap happens in `starVLA/model/modules/vlm/__init__.py::get_vlm_model`,
which routes any `framework.qwenvl.base_vlm` containing "smolvlm" to
`_SmolVLM2_VL_Interface`. Because that interface mirrors `_QWen3_5_VL_Interface`,
the body of this framework is identical to QwenPI — we simply re-register under a
new name so configs can ask for `framework.name=SmolVLM2PI`.
"""

from typing import Optional

from starVLA.model.framework.VLM4A.QwenPI import Qwen_PI
from starVLA.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("SmolVLM2PI")
class SmolVLM2_PI(Qwen_PI):
    """
    SmolVLM2 + layer-wise flow-matching DiT action head.

    SmolVLM2 (Idefics3 architecture) exposes the text tower's `hidden_size` /
    `num_hidden_layers` through `text_config` (e.g. 960 / 32 for the 500M
    variant); `Qwen_PI` reads those values from the wrapper at runtime and
    aligns the layer-wise DiT config automatically.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        backbone_hidden = self.qwen_vl_interface.model.config.hidden_size
        head_dim = self.config.framework.action_model.diffusion_model_cfg.get("attention_head_dim", 64) or 64
        assert backbone_hidden % head_dim == 0, (
            f"[SmolVLM2PI] backbone hidden_size={backbone_hidden} is not divisible by "
            f"attention_head_dim={head_dim}; check `framework.qwenvl.base_vlm` and DiT alignment."
        )


if __name__ == "__main__":
    import argparse

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    parser.add_argument("--attn", type=str, default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    args = parser.parse_args()

    cfg = OmegaConf.create(
        {
            "framework": {
                "name": "SmolVLM2PI",
                "qwenvl": {"base_vlm": args.model_id, "attn_implementation": args.attn},
                "action_model": {"action_dim": 7, "state_dim": 7, "action_horizon": 8},
            },
            "datasets": {"vla_data": {"obs_image_size": None}},
        }
    )

    model = SmolVLM2_PI(cfg)
    print(f"[SmolVLM2PI] backbone hidden_size = {model.qwen_vl_interface.model.config.hidden_size}")

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16),
        "image": [img, img],
        "lang": "Test instruction for SmolVLM2-PI smoke test.",
        "state": np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        forward_output = model([sample])
        print(f"[SmolVLM2PI] action_loss = {forward_output['action_loss'].item():.6f}")

        predict_output = model.predict_action([sample])
        actions = predict_output["normalized_actions"]
        print(f"[SmolVLM2PI] predicted actions shape = {actions.shape}")
    print("[SmolVLM2PI] OK")
