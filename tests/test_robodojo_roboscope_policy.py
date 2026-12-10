# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for the RoboScope Kit RoboDojo Policy adapter and launcher."""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import ClassVar
from unittest import mock

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/robodojo/start_eval_roboscope.sh"
POLICY = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/robodojo/roboscope_robodojo_policy.py"

STATE_KEYS = ["state.left_joints", "state.left_gripper", "state.right_joints", "state.right_gripper"]
STATE_DIMS = {"state.left_joints": 6, "state.left_gripper": 1, "state.right_joints": 6, "state.right_gripper": 1}


def _fake_roboscope_kit() -> types.ModuleType:
    mod = types.ModuleType("roboscope_kit")

    class BenchmarkName(str, Enum):
        ROBODOJO = "robodojo"

    @dataclass(frozen=True)
    class ActionChunk:
        actions: np.ndarray

    @dataclass(frozen=True)
    class PolicyCapabilities:
        supported_benchmarks: tuple
        required_features: tuple
        supported_action_chunk_sizes: tuple = (1,)
        action_representations: dict = field(default_factory=dict)
        observation_strides: dict = field(default_factory=dict)

    mod.ActionChunk = ActionChunk
    mod.BenchmarkName = BenchmarkName
    mod.Observation = object
    mod.Policy = object
    mod.PolicyCapabilities = PolicyCapabilities
    mod.SessionContext = object
    mod.run = lambda policy: None
    return mod


def _import_policy_module() -> types.ModuleType:
    name = "_roboscope_robodojo_policy"
    spec = importlib.util.spec_from_file_location(name, POLICY)
    assert spec is not None and spec.loader is not None

    def _exec() -> types.ModuleType:
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        import roboscope_kit  # noqa: F401
    except ModuleNotFoundError:
        with mock.patch.dict(sys.modules, {"roboscope_kit": _fake_roboscope_kit()}):
            return _exec()
    return _exec()


class _FakeQ99Transform:
    """Stands in for the checkpoint's training transform: per-key q99 scaling to [-1, 1]."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.low = {key: -np.arange(1, dim + 1, dtype=np.float32) for key, dim in STATE_DIMS.items()}
        self.high = {key: np.arange(1, dim + 1, dtype=np.float32) * 2 for key, dim in STATE_DIMS.items()}

    def expected(self, key: str, value: np.ndarray) -> np.ndarray:
        scaled = 2 * (value - self.low[key]) / (self.high[key] - self.low[key]) - 1
        return np.clip(scaled, -1, 1).astype(np.float32)

    def apply(self, data: dict) -> dict:
        self.calls.append({key: np.array(value) for key, value in data.items()})
        return {key: self.expected(key, value) for key, value in data.items()}


class _FakeWrapper:
    init_calls: ClassVar[list[dict]] = []
    predict_calls: ClassVar[list[dict]] = []
    next_actions: ClassVar[np.ndarray | None] = None
    transform: ClassVar[_FakeQ99Transform | None] = None

    def __init__(self, **kwargs):
        type(self).init_calls.append(kwargs)
        self.metadata = {"action_chunk_size": 50}

    def get_norm_processor(self, unnorm_key=None):
        return types.SimpleNamespace(
            unnorm_key=unnorm_key, state_keys=list(STATE_KEYS), state_key_dims=dict(STATE_DIMS), transform=self.transform
        )

    def predict_action(self, examples, unnorm_key=None, **kwargs):
        type(self).predict_calls.append({"examples": examples, "unnorm_key": unnorm_key, "kwargs": kwargs})
        actions = type(self).next_actions
        if actions is None:
            actions = np.zeros((1, 50, 14), dtype=np.float32)
        return {"actions": actions}


class RoboscopeRoboDojoPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _import_policy_module()
        cls.fake_wrapper_mod = types.ModuleType("deployment.model_server.policy_wrapper")
        cls.fake_wrapper_mod.PolicyServerWrapper = _FakeWrapper

    def setUp(self) -> None:
        _FakeWrapper.init_calls = []
        _FakeWrapper.predict_calls = []
        _FakeWrapper.next_actions = None
        _FakeWrapper.transform = _FakeQ99Transform()

    def _context(self) -> types.SimpleNamespace:
        benchmark = types.SimpleNamespace(
            name="robodojo", suite="arx_x5", default_action_representation="robodojo.x5-joint-v1"
        )
        return types.SimpleNamespace(benchmark=benchmark, checkpoint_path="/tmp/model.pt")

    def _load(self, policy) -> object:
        with mock.patch.dict(sys.modules, {"deployment.model_server.policy_wrapper": self.fake_wrapper_mod}):
            return policy.load(self._context())

    def test_load_and_act_match_xpolicylab_client(self) -> None:
        raw_chunk = np.arange(50 * 14, dtype=np.float64).reshape(1, 50, 14) / 100.0
        _FakeWrapper.next_actions = raw_chunk

        rng = np.random.default_rng(3)
        cams = {key: rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8) for key in self.module.IMAGE_KEYS}
        joints = rng.uniform(-3, 3, size=14).astype(np.float32)

        override = "framework.qwenvl.base_vlm=/models/Qwen3-VL-4B-Instruct"
        policy = self.module.StarVLARoboDojoPolicy(
            device="cpu", use_bf16=False, unnorm_key="arx_x5", config_overrides=[override]
        )
        caps = self._load(policy)

        self.assertEqual(
            _FakeWrapper.init_calls[0],
            {
                "ckpt_path": "/tmp/model.pt",
                "device": "cpu",
                "use_bf16": False,
                "unnorm_key": "arx_x5",
                "config_overrides": [override],
            },
        )
        robodojo = self.module.BenchmarkName.ROBODOJO
        self.assertEqual(caps.supported_benchmarks, (robodojo,))
        self.assertEqual(
            caps.required_features,
            ("images.head", "images.left_wrist", "images.right_wrist", "state.joints", "language.instruction"),
        )
        self.assertEqual(caps.supported_action_chunk_sizes, (16,))
        self.assertEqual(caps.observation_strides, {robodojo: 16})
        self.assertEqual(caps.action_representations, {robodojo: "robodojo.x5-joint-v1"})

        obs = types.SimpleNamespace(
            episode_id="insert_tubes-1-0000",
            step=0,
            features={**cams, "state.joints": joints, "language.instruction": "insert the tubes"},
        )
        chunk = policy.act(obs)
        self.assertEqual(chunk.actions.shape, (16, 14))
        self.assertEqual(chunk.actions.dtype, np.float32)
        np.testing.assert_array_equal(chunk.actions, raw_chunk[0, :16].astype(np.float32))

        call = _FakeWrapper.predict_calls[0]
        sent = call["examples"][0]
        self.assertEqual(sent["lang"], "insert the tubes")
        for got, key in zip(sent["image"], self.module.IMAGE_KEYS, strict=True):
            np.testing.assert_array_equal(got, cv.resize(cams[key], (224, 224), interpolation=cv.INTER_AREA))
        # Raw 14D joints are split into the training state keys in order and normalized as one (1, 14) row.
        split = _FakeWrapper.transform.calls[0]
        self.assertEqual(list(split), STATE_KEYS)
        np.testing.assert_array_equal(np.concatenate([split[k] for k in STATE_KEYS], axis=-1), joints[None, :])
        expected_state = np.concatenate([_FakeWrapper.transform.expected(k, split[k]) for k in STATE_KEYS], axis=-1)
        self.assertEqual(sent["state"].shape, (1, 14))
        self.assertEqual(sent["state"].dtype, np.float32)
        np.testing.assert_array_equal(sent["state"], expected_state)
        self.assertEqual(call["unnorm_key"], "arx_x5")
        self.assertEqual(call["kwargs"], {"do_sample": False, "use_ddim": True, "num_ddim_steps": 10})

    def test_rejects_bad_execute_horizon_and_state_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "execute_horizon=51"):
            self._load(self.module.StarVLARoboDojoPolicy(device="cpu", execute_horizon=51))
        with self.assertRaisesRegex(ValueError, "execute_horizon=0"):
            self._load(self.module.StarVLARoboDojoPolicy(device="cpu", execute_horizon=0))

        policy = self.module.StarVLARoboDojoPolicy(device="cpu", execute_horizon=50)
        caps = self._load(policy)
        self.assertEqual(caps.supported_action_chunk_sizes, (50,))
        with self.assertRaisesRegex(ValueError, "expects 14"):
            policy.normalize_state(np.zeros(16, dtype=np.float32))

    def test_main_cli_flags_and_chdir_to_repo_root(self) -> None:
        captured = {}
        with (
            mock.patch.object(self.module, "run", side_effect=lambda p: captured.setdefault("policy", p)),
            mock.patch.object(self.module.os, "chdir") as mock_chdir,
        ):
            self.module.main(
                ["--no-bf16", "--unnorm-key", "arx_x5", "--execute-horizon", "8", "--config-override", "a=1"]
            )
        self.assertEqual(self.module.REPO_ROOT, REPO_ROOT)
        mock_chdir.assert_called_once_with(self.module.REPO_ROOT)
        policy = captured["policy"]
        self.assertFalse(policy.use_bf16)
        self.assertEqual(policy.unnorm_key, "arx_x5")
        self.assertEqual(policy.execute_horizon, 8)
        self.assertEqual(policy.config_overrides, ["a=1"])

        with (
            mock.patch.object(self.module, "run", side_effect=lambda p: captured.__setitem__("policy", p)),
            mock.patch.object(self.module.os, "chdir"),
        ):
            self.module.main([])
        self.assertTrue(captured["policy"].use_bf16)
        self.assertEqual(captured["policy"].unnorm_key, "arx_x5")
        self.assertEqual(captured["policy"].execute_horizon, 16)


class RoboDojoStartEvalLauncherTest(unittest.TestCase):
    def _make_recorder(self, tmp_dir: Path) -> tuple[Path, Path]:
        recorder = tmp_dir / "fake_roboscope"
        output = tmp_dir / "argv.txt"
        recorder.write_text(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                printf '%s\\n' "$@" > {str(output)!r}
                """))
        recorder.chmod(recorder.stat().st_mode | stat.S_IXUSR)
        return recorder, output

    def _run(self, env: dict, *args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPT), *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
        )

    def test_missing_ckpt_and_option_values_fail_without_invoking_roboscope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            env = {k: v for k, v in os.environ.items() if k not in ("CKPT", "STARVLA_DIR", "ROBODOJO_SUITE")}
            env["ROBOSCOPE_BIN"] = str(recorder)

            res = self._run(env, "-s", "arx_x5")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Usage:", res.stderr)
            self.assertFalse(output.exists())

            for bad_flag in ("-c", "--ckpt", "-s", "--suite"):
                res_bad = self._run(env, bad_flag)
                self.assertEqual(res_bad.returncode, 2)
                self.assertIn(f"{bad_flag} requires a value", res_bad.stderr)
                self.assertNotIn("unbound variable", res_bad.stderr)
                self.assertFalse(output.exists())

    def test_defaults_k1_g1_passthrough_and_autotune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            # Leave STARVLA_DIR unset to verify default 4-level repo-root resolution.
            env = {k: v for k, v in os.environ.items() if k not in ("STARVLA_DIR", "ROBODOJO_SUITE")}
            env["ROBOSCOPE_BIN"] = str(recorder)

            res = self._run(
                {
                    **env,
                    "EXECUTE_HORIZON": "8",
                    "ROBODOJO_USE_BF16": "0",
                    "CONFIG_OVERRIDE": "framework.qwenvl.base_vlm=/models/Qwen3-VL-4B-Instruct a.b=1",
                },
                "-c",
                "/tmp/model.pt",
                "--tasks",
                "insert_tubes,build_tower",
                "--episodes",
                "10",
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[:3], ["eval", "robodojo", "arx_x5"])
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "/tmp/model.pt")
            self.assertEqual(argv[argv.index("--tasks") + 1], "insert_tubes,build_tower")
            self.assertEqual(argv[argv.index("--episodes") + 1], "10")
            self.assertEqual(argv[argv.index("--concurrency") + 1], "1")
            self.assertEqual(argv[argv.index("--replicas") + 1], "1")
            policy_arg = argv[argv.index("--policy") + 1]
            self.assertTrue(POLICY.is_file())
            self.assertIn(str(POLICY), policy_arg)
            self.assertIn("--no-bf16", policy_arg)
            self.assertIn("--execute-horizon 8", policy_arg)
            self.assertIn("--config-override framework.qwenvl.base_vlm=/models/Qwen3-VL-4B-Instruct", policy_arg)
            self.assertIn("--config-override a.b=1", policy_arg)

            res_rand = self._run(env, "--suite=arx_x5_randomized", "--ckpt=/tmp/model.pt", "--autotune", "--cuda-mps")
            self.assertEqual(res_rand.returncode, 0, msg=res_rand.stderr)
            argv_rand = output.read_text().splitlines()
            self.assertEqual(argv_rand[:3], ["eval", "robodojo", "arx_x5_randomized"])
            self.assertNotIn("--concurrency", argv_rand)
            self.assertNotIn("--replicas", argv_rand)
            self.assertIn("--cuda-mps", argv_rand)

            res_quick = self._run(env, "-c", "/tmp/model.pt", "--quick-test")
            self.assertEqual(res_quick.returncode, 0, msg=res_quick.stderr)
            argv_quick = output.read_text().splitlines()
            self.assertIn("--quick-test", argv_quick)
            self.assertNotIn("--concurrency", argv_quick)

    def test_detects_local_runtime_without_changing_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            subdir = fake_repo / "work"
            (fake_repo / "robodojo").mkdir(parents=True)
            (fake_repo / "robodojo" / "benchmark-manifest.json").write_text("{}")
            subdir.mkdir(parents=True)
            recorder, output = self._make_recorder(tmp_path)

            env = {**os.environ, "STARVLA_DIR": str(fake_repo), "ROBOSCOPE_BIN": str(recorder)}
            res = self._run(env, "-c", "./ckpts/model.pt", "--output-dir", "./out", cwd=subdir)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[argv.index("--runtime") + 1], str(fake_repo / "robodojo"))
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "./ckpts/model.pt")
            self.assertEqual(argv[argv.index("--output-dir") + 1], "./out")


if __name__ == "__main__":
    unittest.main()
