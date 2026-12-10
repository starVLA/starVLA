"""Unit tests for the InternVL3.5 and SmolVLM2 VLM backbones.

Runs on CPU with tiny randomly initialised models (2 layers, hidden 64), so no
large weight download is needed. Only the *processors* are downloaded from the
Hub (a few MB of tokenizer / preprocessor configs).

Covered:
  1. get_vlm_model dispatch: new names route to the new wrappers, every
     existing name keeps routing to the same class as before.
  2. Each wrapper builds inputs from two images + an instruction, forwards to
     a last hidden state of shape (batch, sequence, hidden), and backprop
     produces finite non-zero gradients in the language model and projector.
  3. InternVLPI / SmolVLM2PI forward returns a finite loss and predict_action
     returns an action chunk of the configured horizon and dimension.
  4. The real pretrained processors load with the installed transformers and
     produce image tokens plus an attention mask of consistent length.
"""

import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from starVLA.model.modules.vlm import get_vlm_model

VLM_PKG = "starVLA.model.modules.vlm"

# (module, class) pairs for every dispatch branch, existing and new.
DISPATCH_TABLE = {
    "QWen2_5": "_QWen_VL_Interface",
    "QWen3": "_QWen3_VL_Interface",
    "QWen3_5": "_QWen3_5_VL_Interface",
    "Gemma4": "_Gemma4_VL_Interface",
    "Molmo2": "_Molmo2_VL_Interface",
    "MiniCPM_V": "_MiniCPM_VL_Interface",
    "Florence2": "_Florence_Interface",
    "CosmosReason2": "_CosmosReason2_Interface",
    "VILA": "_EgoVLA_VILA_Interface",
    "InternVL3_5": "_InternVL3_5_VL_Interface",
    "SmolVLM2": "_SmolVLM2_VL_Interface",
}

EXISTING_NAME_TO_MODULE = [
    ("Qwen/Qwen2.5-VL-3B-Instruct", "QWen2_5"),
    ("Qwen/Qwen2.5-VL-7B-Instruct", "QWen2_5"),
    ("some/ckpt/nora-3b", "QWen2_5"),
    ("Qwen/Qwen3-VL-4B-Instruct", "QWen3"),
    ("Qwen/Qwen3-VL-8B-Instruct", "QWen3"),
    ("Qwen/Qwen3.5-VL-4B-Instruct", "QWen3_5"),
    ("google/gemma-4-E2B-it", "Gemma4"),
    ("allenai/Molmo2-4B", "Molmo2"),
    ("openbmb/MiniCPM-V-4.6", "MiniCPM_V"),
    ("microsoft/Florence-2-large", "Florence2"),
    ("nvidia/Cosmos-Reason2-8B", "CosmosReason2"),
    ("Efficient-Large-Model/VILA1.5-3b", "VILA"),
    ("some/ckpt/EgoVLA", "VILA"),
]

NEW_NAME_TO_MODULE = [
    ("OpenGVLab/InternVL3_5-1B-HF", "InternVL3_5"),
    ("OpenGVLab/InternVL3_5-2B-HF", "InternVL3_5"),
    ("OpenGVLab/InternVL3_5-4B-HF", "InternVL3_5"),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "SmolVLM2"),
    ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "SmolVLM2"),
]


def _wrapper_cfg(model_id):
    return OmegaConf.create(
        {
            "framework": {"qwenvl": {"base_vlm": model_id, "attn_implementation": "sdpa"}},
            "datasets": {"vla_data": {}},
        }
    )


def _framework_cfg(model_id, framework_name):
    return OmegaConf.create(
        {
            "framework": {
                "name": framework_name,
                "qwenvl": {"base_vlm": model_id, "attn_implementation": "sdpa"},
                "action_model": {"action_dim": 7, "state_dim": 7, "action_horizon": 4},
            },
            "datasets": {"vla_data": {"obs_image_size": None}},
        }
    )


def _random_image(size=224):
    return Image.fromarray(np.random.randint(0, 255, (size, size, 3), dtype=np.uint8))


class DispatchTest(unittest.TestCase):
    """Routing only: stub every wrapper module so no model is loaded."""

    def _run_with_stubs(self, name_to_module):
        stub_modules = {}
        stub_classes = {}
        for module_name, class_name in DISPATCH_TABLE.items():
            module = types.ModuleType(f"{VLM_PKG}.{module_name}")
            cls = type(class_name, (), {"__init__": lambda self, config: None})
            setattr(module, class_name, cls)
            stub_modules[f"{VLM_PKG}.{module_name}"] = module
            stub_classes[module_name] = cls

        with mock.patch.dict(sys.modules, stub_modules):
            for vlm_name, module_name in name_to_module:
                cfg = OmegaConf.create({"framework": {"qwenvl": {"base_vlm": vlm_name}}})
                instance = get_vlm_model(cfg)
                self.assertIs(
                    type(instance),
                    stub_classes[module_name],
                    f"{vlm_name} routed to {type(instance).__name__}, expected {module_name}",
                )

    def test_existing_names_keep_their_classes(self):
        self._run_with_stubs(EXISTING_NAME_TO_MODULE)

    def test_new_names_route_to_new_wrappers(self):
        self._run_with_stubs(NEW_NAME_TO_MODULE)

    def test_unknown_name_still_raises(self):
        cfg = OmegaConf.create({"framework": {"qwenvl": {"base_vlm": "totally/unknown-model"}}})
        with self.assertRaises(NotImplementedError):
            get_vlm_model(cfg)


_PROCESSOR_CACHE = {}


def _get_processor(model_id):
    if model_id not in _PROCESSOR_CACHE:
        from transformers import AutoProcessor

        _PROCESSOR_CACHE[model_id] = AutoProcessor.from_pretrained(model_id)
    return _PROCESSOR_CACHE[model_id]


INTERNVL_ID = "OpenGVLab/InternVL3_5-1B-HF"
SMOLVLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
HIDDEN = 64


def _tiny_internvl(processor):
    from transformers import AutoConfig, InternVLConfig, InternVLForConditionalGeneration
    from transformers.models.internvl.configuration_internvl import InternVLVisionConfig

    vision = InternVLVisionConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        image_size=448,
        patch_size=14,
    )
    text = AutoConfig.for_model(
        "qwen2",
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=len(processor.tokenizer) + 8,
    )
    config = InternVLConfig(
        vision_config=vision,
        text_config=text,
        downsample_ratio=0.5,
        image_token_id=processor.image_token_id,
    )
    torch.manual_seed(0)
    return InternVLForConditionalGeneration(config)


def _tiny_smolvlm(processor):
    from transformers import AutoConfig, SmolVLMConfig, SmolVLMForConditionalGeneration
    from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig

    # patch_size lives in the model vision config, not the image processor
    real_cfg = AutoConfig.from_pretrained(SMOLVLM_ID)
    image_size = real_cfg.vision_config.image_size
    patch_size = real_cfg.vision_config.patch_size
    scale_factor = real_cfg.scale_factor

    vision = SmolVLMVisionConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        image_size=image_size,
        patch_size=patch_size,
    )
    text = AutoConfig.for_model(
        "llama",
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=len(processor.tokenizer) + 8,
    )
    config = SmolVLMConfig(
        vision_config=vision,
        text_config=text,
        scale_factor=scale_factor,
        image_token_id=processor.image_token_id,
    )
    torch.manual_seed(0)
    return SmolVLMForConditionalGeneration(config)


def _make_interface(model_id, tiny_builder, interface_cls, model_cls):
    processor = _get_processor(model_id)
    tiny_model = tiny_builder(processor)
    with mock.patch.object(model_cls, "from_pretrained", return_value=tiny_model):
        return interface_cls(_wrapper_cfg(model_id))


def _assert_grads_finite_nonzero(test, parameters, label):
    grads = [p.grad for p in parameters if p.grad is not None]
    test.assertTrue(len(grads) > 0, f"no gradients reached {label}")
    total = sum(g.abs().sum().item() for g in grads)
    test.assertTrue(all(torch.isfinite(g).all().item() for g in grads), f"non-finite gradient in {label}")
    test.assertGreater(total, 0.0, f"all-zero gradients in {label}")


class InternVL35WrapperTest(unittest.TestCase):
    def setUp(self):
        from transformers import InternVLForConditionalGeneration

        from starVLA.model.modules.vlm.InternVL3_5 import _InternVL3_5_VL_Interface

        self.iface = _make_interface(
            INTERNVL_ID, _tiny_internvl, _InternVL3_5_VL_Interface, InternVLForConditionalGeneration
        )

    def test_inputs_forward_backward(self):
        img_a, img_b = _random_image(), _random_image()
        batch = self.iface.build_qwenvl_inputs(
            images=[[img_a, img_b], [img_b, img_a]],
            instructions=["Pick up the red block.", "Stack the green cube on the blue cube."],
        )
        self.assertIn("pixel_values", batch)
        self.assertEqual(batch["attention_mask"].shape, batch["input_ids"].shape)
        self.assertTrue((batch["input_ids"] == self.iface.processor.image_token_id).any().item())

        out = self.iface(**batch, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
        bsz, seq_len = batch["input_ids"].shape
        self.assertEqual(tuple(hidden.shape), (bsz, seq_len, HIDDEN))
        self.assertEqual(len(out.hidden_states), self.iface.model.config.text_config.num_hidden_layers + 1)

        hidden.float().square().mean().backward()
        _assert_grads_finite_nonzero(self, self.iface.model.language_model.parameters(), "InternVL language model")
        _assert_grads_finite_nonzero(
            self, self.iface.model.multi_modal_projector.parameters(), "InternVL projector (multi_modal_projector)"
        )

    def test_hidden_size_alignment(self):
        self.assertEqual(self.iface.model.config.hidden_size, self.iface.model.config.text_config.hidden_size)


class SmolVLM2WrapperTest(unittest.TestCase):
    def setUp(self):
        from transformers import SmolVLMForConditionalGeneration

        from starVLA.model.modules.vlm.SmolVLM2 import _SmolVLM2_VL_Interface

        processor = _get_processor(SMOLVLM_ID)
        processor.image_processor.do_image_splitting = False
        self.iface = _make_interface(SMOLVLM_ID, _tiny_smolvlm, _SmolVLM2_VL_Interface, SmolVLMForConditionalGeneration)

    def test_inputs_forward_backward(self):
        img_a, img_b = _random_image(), _random_image()
        batch = self.iface.build_qwenvl_inputs(
            images=[[img_a, img_b], [img_b, img_a]],
            instructions=["Pick up the red block.", "Stack the green cube on the blue cube."],
        )
        self.assertIn("pixel_values", batch)
        self.assertIn("pixel_attention_mask", batch)
        self.assertEqual(batch["attention_mask"].shape, batch["input_ids"].shape)
        self.assertTrue((batch["input_ids"] == self.iface.processor.image_token_id).any().item())

        out = self.iface(**batch, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
        bsz, seq_len = batch["input_ids"].shape
        self.assertEqual(tuple(hidden.shape), (bsz, seq_len, HIDDEN))
        self.assertEqual(len(out.hidden_states), self.iface.model.config.text_config.num_hidden_layers + 1)

        hidden.float().square().mean().backward()
        _assert_grads_finite_nonzero(self, self.iface.model.model.text_model.parameters(), "SmolVLM text model")
        _assert_grads_finite_nonzero(self, self.iface.model.model.connector.parameters(), "SmolVLM connector")

    def test_hidden_size_alignment(self):
        self.assertEqual(self.iface.model.config.hidden_size, self.iface.model.config.text_config.hidden_size)


class FrameworkTest(unittest.TestCase):
    def _check_framework(self, framework_cls, model_id, tiny_builder, model_cls):
        processor = _get_processor(model_id)
        tiny_model = tiny_builder(processor)
        cfg = _framework_cfg(model_id, framework_cls.__name__)
        with mock.patch.object(model_cls, "from_pretrained", return_value=tiny_model):
            model = framework_cls(cfg)
        model.eval()

        img = _random_image()
        samples = [
            {
                "action": np.random.uniform(-1, 1, size=(8, 7)).astype(np.float32),
                "image": [img, img],
                "lang": "Pick up the red block.",
                "state": np.random.uniform(-1, 1, size=(1, 7)).astype(np.float32),
            },
            {
                "action": np.random.uniform(-1, 1, size=(8, 7)).astype(np.float32),
                "image": [img, img],
                "lang": "Stack the green cube on the blue cube.",
                "state": np.random.uniform(-1, 1, size=(1, 7)).astype(np.float32),
            },
        ]
        loss = model(samples)["action_loss"]
        self.assertTrue(torch.isfinite(loss).item(), "framework loss is not finite")

        out = model.predict_action([samples[0]])
        actions = out["normalized_actions"]
        horizon = int(cfg.framework.action_model.action_horizon)
        self.assertEqual(actions.shape, (1, horizon, 7))
        self.assertTrue(np.isfinite(actions).all(), "predicted actions are not finite")

    def test_internvl_pi(self):
        from transformers import InternVLForConditionalGeneration

        from starVLA.model.framework.VLM4A.InternVLPI import InternVL_PI

        self._check_framework(InternVL_PI, INTERNVL_ID, _tiny_internvl, InternVLForConditionalGeneration)

    def test_smolvlm2_pi(self):
        from transformers import SmolVLMForConditionalGeneration

        from starVLA.model.framework.VLM4A.SmolVLM2PI import SmolVLM2_PI

        processor = _get_processor(SMOLVLM_ID)
        processor.image_processor.do_image_splitting = False
        self._check_framework(SmolVLM2_PI, SMOLVLM_ID, _tiny_smolvlm, SmolVLMForConditionalGeneration)


class RealProcessorTest(unittest.TestCase):
    """Load the real pretrained processors (config/tokenizer files only)."""

    def _check_processor(self, model_id):
        processor = _get_processor(model_id)
        img_a, img_b = _random_image(), _random_image()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_a},
                    {"type": "image", "image": img_b},
                    {"type": "text", "text": "What should the robot do next?"},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        self.assertEqual(inputs["attention_mask"].shape, inputs["input_ids"].shape)
        image_token_count = (inputs["input_ids"] == processor.image_token_id).sum().item()
        self.assertGreater(image_token_count, 0, f"no image tokens produced for {model_id}")
        self.assertIn("pixel_values", inputs)

    def test_internvl_processor(self):
        self._check_processor(INTERNVL_ID)

    def test_smolvlm_processor(self):
        self._check_processor(SMOLVLM_ID)


if __name__ == "__main__":
    unittest.main()
