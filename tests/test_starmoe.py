"""Unit tests for starMoE support (Qwen3-VL-MoE, Qwen4-MoE, QwenOFT, and trainer helpers)."""

import importlib
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf


class _FakeTokenizer:
    def __init__(self, mapping):
        self.mapping = mapping
        self.padding_side = "right"

    def __call__(self, text, add_special_tokens=False):
        if text in self.mapping:
            return {"input_ids": list(self.mapping[text])}
        ids = []
        for ch in text:
            if ch not in self.mapping:
                raise KeyError(f"Unknown token {ch!r}")
            ids.extend(self.mapping[ch])
        return {"input_ids": ids}


class _FakeBatch(dict):
    def to(self, device):
        return _FakeBatch({k: v.to(device) if torch.is_tensor(v) else v for k, v in self.items()})


class _FakeProcessor:
    def __init__(self, mapping):
        self.tokenizer = _FakeTokenizer(mapping)
        self.calls = []

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append((conversations, kwargs))
        batch_size = len(conversations)
        ids = torch.tensor([[1, 2, 7, 7, 3]] * batch_size, dtype=torch.long)
        return _FakeBatch({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


class _FakeBaseModel(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        batch_size, seq_len = input_ids.shape
        hidden = torch.ones((batch_size, seq_len, self.hidden_size), dtype=torch.float32)
        return types.SimpleNamespace(last_hidden_state=hidden)


class _FakeHFVLM(nn.Module):
    def __init__(self, hidden_size=8, model_type="qwen3_vl_moe"):
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type=model_type,
            text_config=types.SimpleNamespace(hidden_size=hidden_size),
            use_cache=True,
        )
        self.model = _FakeBaseModel(hidden_size=hidden_size)
        self.model.language_model = types.SimpleNamespace(gradient_checkpointing=False)
        self.embed = nn.Embedding(16, hidden_size)
        self.lm_head = nn.Linear(hidden_size, 16)
        self.grad_ckpt_kwargs = None
        self.forward_calls = []

    @property
    def device(self):
        return torch.device("cpu")

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, **kwargs):
        self.forward_calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        batch_size, seq_len = input_ids.shape
        hidden = torch.full((batch_size, seq_len, self.config.text_config.hidden_size), 2.0, dtype=torch.float32)
        return types.SimpleNamespace(hidden_states=(hidden,))


class StarMoEVLMDispatchTest(unittest.TestCase):
    def test_vlm_dispatch_supports_qwen4_and_model_type(self):
        from starVLA.model.modules.vlm import get_vlm_model

        sentinel = object()
        fake_qwen4 = types.ModuleType("starVLA.model.modules.vlm.QWen4")
        fake_qwen4.Qwen4VLInterface = mock.MagicMock(return_value=sentinel)

        cfg = OmegaConf.create({"framework": {"qwenvl": {"model_type": "qwen4_moe", "base_vlm": "models/custom"}}})
        with mock.patch.dict(sys.modules, {"starVLA.model.modules.vlm.QWen4": fake_qwen4}):
            result = get_vlm_model(cfg)
        self.assertIs(result, sentinel)
        fake_qwen4.Qwen4VLInterface.assert_called_once_with(cfg)

    def test_vlm_dispatch_supports_qwen3_moe_model_type(self):
        from starVLA.model.modules.vlm import get_vlm_model

        sentinel = object()
        fake_qwen3 = types.ModuleType("starVLA.model.modules.vlm.QWen3")
        fake_qwen3._QWen3_VL_Interface = mock.MagicMock(return_value=sentinel)

        cfg = OmegaConf.create({"framework": {"qwenvl": {"model_type": "qwen3_vl_moe", "base_vlm": "models/exported"}}})
        with mock.patch.dict(sys.modules, {"starVLA.model.modules.vlm.QWen3": fake_qwen3}):
            result = get_vlm_model(cfg)
        self.assertIs(result, sentinel)
        fake_qwen3._QWen3_VL_Interface.assert_called_once_with(cfg)


class Qwen3VLMoeInterfaceTest(unittest.TestCase):
    def test_qwen3_selects_moe_class_and_skips_ep_in_single_process(self):
        qwen3_mod = importlib.import_module("starVLA.model.modules.vlm.QWen3")
        fake_moe_model = _FakeHFVLM(hidden_size=16, model_type="qwen3_vl_moe")
        fake_dense_cls = mock.MagicMock()
        fake_moe_cls = mock.MagicMock()
        fake_moe_cls.from_pretrained.return_value = fake_moe_model
        fake_processor = _FakeProcessor({"🔍": [7]})

        cfg = OmegaConf.create(
            {
                "framework": {
                    "qwenvl": {
                        "base_vlm": "Qwen/Qwen3-VL-30B-A3B-Instruct",
                        "moe_ep_size": 4,
                    }
                },
                "trainer": {"gradient_checkpointing": True},
                "datasets": {"vla_data": {}},
            }
        )

        with (
            mock.patch.object(
                qwen3_mod.AutoConfig, "from_pretrained", return_value=types.SimpleNamespace(model_type="qwen3_vl_moe")
            ),
            mock.patch.object(qwen3_mod, "Qwen3VLMoeForConditionalGeneration", fake_moe_cls),
            mock.patch.object(qwen3_mod, "Qwen3VLForConditionalGeneration", fake_dense_cls),
            mock.patch.object(qwen3_mod.AutoProcessor, "from_pretrained", return_value=fake_processor),
            mock.patch.object(qwen3_mod, "_enable_qwen3_vl_moe_deepspeed_ep") as ep_mock,
        ):
            iface = qwen3_mod._QWen3_VL_Interface(cfg)

        fake_moe_cls.from_pretrained.assert_called_once()
        fake_dense_cls.from_pretrained.assert_not_called()
        ep_mock.assert_not_called()
        self.assertEqual(iface.model.config.hidden_size, 16)
        self.assertEqual(iface.processor.tokenizer.padding_side, "left")
        self.assertFalse(iface.model.config.use_cache)
        self.assertEqual(iface.model.grad_ckpt_kwargs, {"use_reentrant": False})
        self.assertTrue(iface.model.model.language_model.gradient_checkpointing)

        # Verify forward_last_hidden_state bypasses the causal-LM wrapper.
        input_ids = torch.tensor([[1, 7, 7, 2]])
        hidden = iface.forward_last_hidden_state(input_ids=input_ids)
        self.assertEqual(tuple(hidden.shape), (1, 4, 16))
        self.assertEqual(len(fake_moe_model.forward_calls), 0)
        self.assertEqual(len(fake_moe_model.model.calls), 1)
        self.assertFalse(fake_moe_model.model.calls[0]["output_hidden_states"])
        self.assertFalse(fake_moe_model.model.calls[0]["use_cache"])


class Qwen4VLInterfaceTest(unittest.TestCase):
    def test_qwen4_loads_and_iterates_independent_samples(self):
        qwen4_mod = importlib.import_module("starVLA.model.modules.vlm.QWen4")
        fake_model = _FakeHFVLM(hidden_size=12, model_type="qwen4_moe")
        fake_auto_cls = mock.MagicMock()
        fake_auto_cls.from_pretrained.return_value = fake_model
        fake_processor = _FakeProcessor({"◆": [7]})

        cfg = OmegaConf.create(
            {
                "framework": {
                    "qwenvl": {
                        "model_type": "qwen4_moe",
                        "base_vlm": "models/Qwen4-35B-A3B",
                        "attn_implementation": "sdpa",
                    }
                },
                "datasets": {"vla_data": {}},
            }
        )

        with (
            mock.patch.object(
                qwen4_mod.AutoConfig, "from_pretrained", return_value=types.SimpleNamespace(model_type="qwen4_moe")
            ),
            mock.patch.object(qwen4_mod, "AutoModelForMultimodalLM", fake_auto_cls),
            mock.patch.object(qwen4_mod.AutoProcessor, "from_pretrained", return_value=fake_processor),
        ):
            iface = qwen4_mod.Qwen4VLInterface(cfg)

        self.assertEqual(iface.model.config.hidden_size, 12)
        results = list(iface.iter_action_features([["img0"], ["img1"]], ["pick red", "pick blue"]))
        self.assertEqual(len(results), 2)
        self.assertEqual(len(fake_model.model.calls), 2)
        for ids, hidden in results:
            self.assertEqual(tuple(ids.shape), (1, 5))
            self.assertEqual(tuple(hidden.shape), (1, 5, 12))


class QwenOFTMoEIntegrationTest(unittest.TestCase):
    def _build_oft(self, fake_vlm, action_token=None):
        oft_mod = importlib.import_module("starVLA.model.framework.VLM4A.QwenOFT")
        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenOFT",
                    "qwenvl": {"base_vlm": "dummy"},
                    "action_model": {
                        "action_model_type": "MLP",
                        "action_dim": 7,
                        "action_horizon": 2,
                    },
                    **({"action_token": action_token} if action_token is not None else {}),
                },
                "datasets": {"vla_data": {"obs_image_size": [224, 224]}},
            }
        )
        with mock.patch.object(oft_mod, "get_vlm_model", return_value=fake_vlm):
            return oft_mod.Qwenvl_OFT(cfg)

    def test_custom_action_token_validation_and_iter_action_features(self):
        fake_model = _FakeHFVLM(hidden_size=8, model_type="qwen4_moe")
        fake_model.config.hidden_size = 8
        fake_vlm = types.SimpleNamespace(
            model=fake_model,
            processor=_FakeProcessor({"◆": [7], "bad": [1, 2], "badbad": [1, 2, 1, 2]}),
            iter_action_features=lambda images, instructions: [
                (torch.tensor([[1, 7, 7, 3]]), torch.ones((1, 4, 8))) for _ in instructions
            ],
        )

        with self.assertRaises(ValueError):
            self._build_oft(fake_vlm, action_token="bad")

        oft = self._build_oft(fake_vlm, action_token="◆")
        self.assertEqual(oft.action_token, "◆")
        self.assertEqual(oft.action_token_id, 7)
        self.assertEqual(oft.obs_image_size, (224, 224))
        self.assertIs(oft.get_input_embeddings(), fake_model.embed)
        self.assertIs(oft.get_output_embeddings(), fake_model.lm_head)

        examples = [
            {"image": ["img"], "lang": "pick cube", "action": np.zeros((2, 7), dtype=np.float32)},
            {"image": ["img"], "lang": "place cube", "action": np.zeros((2, 7), dtype=np.float32)},
        ]
        out = oft(examples)
        self.assertIn("action_loss", out)
        self.assertTrue(torch.isfinite(out["action_loss"]))

    def test_forward_last_hidden_state_preferred_over_full_lm_forward(self):
        fake_model = _FakeHFVLM(hidden_size=8, model_type="qwen3_vl_moe")
        fake_model.config.hidden_size = 8
        forward_last_hidden = mock.MagicMock(return_value=torch.ones((1, 5, 8)))
        fake_vlm = mock.MagicMock()
        fake_vlm.model = fake_model
        fake_vlm.processor = _FakeProcessor({"🔍": [7]})
        fake_vlm.build_qwenvl_inputs.return_value = _FakeBatch({"input_ids": torch.tensor([[1, 2, 7, 7, 3]])})
        fake_vlm.forward_last_hidden_state = forward_last_hidden
        del fake_vlm.iter_action_features

        oft = self._build_oft(fake_vlm)
        out = oft([{"image": ["img"], "lang": "pick cube", "action": np.zeros((2, 7), dtype=np.float32)}])
        self.assertTrue(torch.isfinite(out["action_loss"]))
        forward_last_hidden.assert_called_once()
        fake_vlm.assert_not_called()

    def test_legacy_vlm_fallback_and_predict_action(self):
        from PIL import Image

        fake_model = _FakeHFVLM(hidden_size=8, model_type="qwen2_5_vl")
        fake_model.config.hidden_size = 8
        fake_vlm = mock.MagicMock()
        fake_vlm.model = fake_model
        fake_vlm.processor = _FakeProcessor({"🔍": [7]})
        fake_vlm.build_qwenvl_inputs.return_value = _FakeBatch({"input_ids": torch.tensor([[1, 2, 7, 7, 3]])})
        fake_vlm.return_value = types.SimpleNamespace(hidden_states=(torch.ones((1, 5, 8)),))
        del fake_vlm.iter_action_features
        del fake_vlm.forward_last_hidden_state

        oft = self._build_oft(fake_vlm)
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        pred = oft.predict_action(examples=[{"image": [img], "lang": "pick cube"}])
        self.assertEqual(pred["normalized_actions"].shape, (1, 2, 7))
        self.assertEqual(pred["normalized_actions"].dtype, np.float32)
        fake_vlm.assert_called_once()


class TrainStarVLAMoEHelpersTest(unittest.TestCase):
    def setUp(self):
        self._old_disable = os.environ.get("STARVLA_DISABLE_DEEPSPEED")
        os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"

    def tearDown(self):
        if self._old_disable is None:
            os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
        else:
            os.environ["STARVLA_DISABLE_DEEPSPEED"] = self._old_disable

    def test_has_deepspeed_moe_params_detection(self):
        train_mod = importlib.import_module("starVLA.training.train_starvla")
        regular_param = nn.Parameter(torch.zeros(2, 2))
        moe_param = nn.Parameter(torch.zeros(2, 2))
        moe_param.allreduce = False
        moe_param.group_name = "ep_size_4"

        self.assertFalse(train_mod._has_deepspeed_moe_params([{"params": [regular_param]}]))
        self.assertTrue(train_mod._has_deepspeed_moe_params([{"params": [regular_param, moe_param]}]))

    def test_get_state_dict_handles_fsdp_zero3_and_non_main_rank(self):
        from accelerate.utils import DistributedType

        train_mod = importlib.import_module("starVLA.training.train_starvla")
        model = nn.Linear(2, 2)

        # FSDP calls get_state_dict on all ranks (including non-main).
        fsdp_acc = mock.MagicMock()
        fsdp_acc.distributed_type = DistributedType.FSDP
        fsdp_acc.is_main_process = False
        fsdp_acc.get_state_dict.return_value = {"w": 1}
        self.assertEqual(train_mod._get_state_dict(fsdp_acc, model), {"w": 1})
        fsdp_acc.get_state_dict.assert_called_once_with(model)

        # ZeRO-3 calls get_state_dict on all ranks.
        zero3_acc = mock.MagicMock()
        zero3_acc.distributed_type = DistributedType.DEEPSPEED
        zero3_acc.state = types.SimpleNamespace(deepspeed_plugin=types.SimpleNamespace(zero_stage=3))
        zero3_acc.is_main_process = False
        zero3_acc.get_state_dict.return_value = {"w": 2}
        self.assertEqual(train_mod._get_state_dict(zero3_acc, model), {"w": 2})

        # Non-FSDP non-ZeRO3 returns None on non-main rank.
        zero2_acc = mock.MagicMock()
        zero2_acc.distributed_type = DistributedType.DEEPSPEED
        zero2_acc.state = types.SimpleNamespace(deepspeed_plugin=types.SimpleNamespace(zero_stage=2))
        zero2_acc.is_main_process = False
        self.assertIsNone(train_mod._get_state_dict(zero2_acc, model))
        zero2_acc.get_state_dict.assert_not_called()

    def test_materialize_qwen_moe_ep_state_dict_restores_hf_keys(self):
        train_mod = importlib.import_module("starVLA.training.train_starvla")
        expert0 = types.SimpleNamespace(
            gate_up_proj=types.SimpleNamespace(weight=torch.arange(12, dtype=torch.float32).reshape(4, 3)),
            down_proj=types.SimpleNamespace(weight=torch.arange(6, dtype=torch.float32).reshape(3, 2)),
        )
        gate_w = torch.ones((2, 3), dtype=torch.float32)
        ds_moe = types.SimpleNamespace(
            ep_group="ep0",
            experts=types.SimpleNamespace(deepspeed_experts=[expert0]),
            gate=types.SimpleNamespace(wg=types.SimpleNamespace(weight=gate_w)),
        )
        layer0 = types.SimpleNamespace(mlp=types.SimpleNamespace(moe=types.SimpleNamespace(deepspeed_moe=ds_moe)))
        raw_model = types.SimpleNamespace(
            qwen_vl_interface=types.SimpleNamespace(
                model=types.SimpleNamespace(
                    model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[layer0]))
                )
            )
        )
        trainer = train_mod.VLATrainer.__new__(train_mod.VLATrainer)
        trainer.model = raw_model
        trainer.accelerator = types.SimpleNamespace(is_main_process=True)

        def _fake_gather(tensor, gather_list=None, dst=0, group=None):
            if gather_list is not None:
                gather_list[0].copy_(tensor)
                gather_list[1].copy_(tensor + 100.0)

        state_dict = {
            "action_model.weight": torch.zeros(1),
            "qwen_vl_interface.model.model.language_model.layers.0.mlp.moe.deepspeed_moe.gate.wg.weight": gate_w,
        }
        with (
            mock.patch.object(train_mod.dist, "is_initialized", return_value=True),
            mock.patch.object(train_mod.dist, "get_rank", return_value=0),
            mock.patch.object(train_mod.dist, "get_global_rank", return_value=0),
            mock.patch.object(train_mod.dist, "get_world_size", return_value=2),
            mock.patch.object(train_mod.dist, "gather", side_effect=_fake_gather),
        ):
            materialized = trainer._materialize_qwen_moe_ep_state_dict(state_dict)

        prefix = "qwen_vl_interface.model.model.language_model.layers.0.mlp."
        self.assertIn("action_model.weight", materialized)
        self.assertFalse(any(".mlp.moe.deepspeed_moe." in k for k in materialized))
        self.assertEqual(tuple(materialized[prefix + "experts.gate_up_proj"].shape), (2, 3, 4))
        self.assertEqual(tuple(materialized[prefix + "experts.down_proj"].shape), (2, 2, 3))
        torch.testing.assert_close(materialized[prefix + "gate.weight"], gate_w)


if __name__ == "__main__":
    unittest.main()
