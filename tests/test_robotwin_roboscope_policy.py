# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for the RoboScope Kit RoboTwin 2.0 Policy adapter and launcher."""

from __future__ import annotations

import importlib.util
import os
import shlex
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
SCRIPT = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/robotwin/start_eval_roboscope.sh"
POLICY = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/robotwin/roboscope_robotwin_policy.py"


def _fake_roboscope_kit() -> types.ModuleType:
    mod = types.ModuleType("roboscope_kit")

    class BenchmarkName(str, Enum):
        LIBERO = "libero"
        ROBOTWIN = "robotwin"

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
    name = "_roboscope_robotwin_policy"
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


class _FakeWrapper:
    init_calls: ClassVar[list[dict]] = []
    predict_calls: ClassVar[list[dict]] = []
    next_actions: ClassVar[np.ndarray | None] = None

    def __init__(self, **kwargs):
        type(self).init_calls.append(kwargs)
        self.metadata = {"action_chunk_size": 16}

    def predict_action(self, examples, unnorm_key=None, **kwargs):
        type(self).predict_calls.append({"examples": examples, "unnorm_key": unnorm_key, "kwargs": kwargs})
        actions = type(self).next_actions
        if actions is None:
            actions = np.arange(16 * 14, dtype=np.float32).reshape(1, 16, 14)
        return {"actions": actions}


class RoboscopeRoboTwinPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _import_policy_module()

    def setUp(self) -> None:
        _FakeWrapper.init_calls = []
        _FakeWrapper.predict_calls = []
        _FakeWrapper.next_actions = None

    def test_load_and_act_parity_truncation_and_no_double_remap(self) -> None:
        fake_wrapper_mod = types.ModuleType("deployment.model_server.policy_wrapper")
        fake_wrapper_mod.PolicyServerWrapper = _FakeWrapper

        # Return 20 steps with float64 to verify [:chunk_size] truncation and float32 output dtype.
        raw_chunk = np.arange(20 * 14, dtype=np.float64).reshape(1, 20, 14)
        _FakeWrapper.next_actions = raw_chunk

        rng = np.random.default_rng(1)
        head = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        left = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        right = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)

        policy = self.module.StarVLARoboTwinPolicy(device="cpu", use_bf16=False, unnorm_key="new_embodiment")
        benchmark = types.SimpleNamespace(
            name="robotwin", suite="demo_clean", default_action_representation="robotwin.qpos-v1"
        )
        context = types.SimpleNamespace(benchmark=benchmark, checkpoint_path="/tmp/model.pt")

        with mock.patch.dict(sys.modules, {"deployment.model_server.policy_wrapper": fake_wrapper_mod}):
            caps = policy.load(context)

        self.assertEqual(
            _FakeWrapper.init_calls[0],
            {
                "ckpt_path": "/tmp/model.pt",
                "device": "cpu",
                "use_bf16": False,
                "unnorm_key": "new_embodiment",
                "config_overrides": [],
            },
        )
        self.assertEqual(caps.supported_benchmarks, (self.module.BenchmarkName.ROBOTWIN,))
        self.assertEqual(
            caps.required_features, ("images.head", "images.left_wrist", "images.right_wrist", "language.instruction")
        )
        self.assertEqual(caps.supported_action_chunk_sizes, (16,))
        self.assertEqual(caps.observation_strides, {self.module.BenchmarkName.ROBOTWIN: 16})
        self.assertEqual(caps.action_representations, {self.module.BenchmarkName.ROBOTWIN: "robotwin.qpos-v1"})

        obs = types.SimpleNamespace(
            episode_id="ep-0",
            step=0,
            features={
                "images.head": head,
                "images.left_wrist": left,
                "images.right_wrist": right,
                "language.instruction": "adjust the bottle",
            },
        )
        chunk = policy.act(obs)
        self.assertEqual(chunk.actions.shape, (16, 14))
        self.assertEqual(chunk.actions.dtype, np.float32)
        np.testing.assert_array_equal(chunk.actions, raw_chunk[0, :16].astype(np.float32))
        call = _FakeWrapper.predict_calls[0]
        sent = call["examples"][0]
        self.assertNotIn("state", sent)
        self.assertEqual(sent["lang"], "adjust the bottle")
        self.assertEqual(call["unnorm_key"], "new_embodiment")
        self.assertEqual(call["kwargs"], {"do_sample": False, "use_ddim": True, "num_ddim_steps": 10})
        for got_img, raw_img in zip(sent["image"], (head, left, right), strict=True):
            np.testing.assert_array_equal(got_img, cv.resize(raw_img, (224, 224), interpolation=cv.INTER_AREA))

    def test_main_cli_flags_and_chdir_to_repo_root(self) -> None:
        captured = {}
        with (
            mock.patch.object(self.module, "run", side_effect=lambda p: captured.setdefault("policy", p)),
            mock.patch.object(self.module.os, "chdir") as mock_chdir,
        ):
            self.module.main(
                [
                    "--no-bf16",
                    "--unnorm-key",
                    "new_embodiment",
                    "--config-override",
                    "framework.qwenvl.base_vlm=/models/Qwen3-VL-4B-Instruct",
                    "--config-override",
                    "framework.action_model.action_horizon=16",
                ]
            )
        self.assertEqual(self.module.REPO_ROOT, REPO_ROOT)
        mock_chdir.assert_called_once_with(self.module.REPO_ROOT)
        policy = captured["policy"]
        self.assertFalse(policy.use_bf16)
        self.assertEqual(policy.unnorm_key, "new_embodiment")
        self.assertEqual(
            policy.config_overrides,
            [
                "framework.qwenvl.base_vlm=/models/Qwen3-VL-4B-Instruct",
                "framework.action_model.action_horizon=16",
            ],
        )


class RoboTwinStartEvalLauncherTest(unittest.TestCase):
    def _make_recorder(self, tmp_dir: Path) -> tuple[Path, Path]:
        recorder = tmp_dir / "fake_roboscope"
        output = tmp_dir / "argv.txt"
        recorder.write_text(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                printf '%s\\n' "$@" > {str(output)!r}
                """))
        recorder.chmod(recorder.stat().st_mode | stat.S_IXUSR)
        return recorder, output

    def test_missing_ckpt_exits_nonzero_without_invoking_roboscope(self) -> None:
        repo_root = REPO_ROOT
        script = SCRIPT
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            env = {k: v for k, v in os.environ.items() if k not in ("CKPT", "STARVLA_DIR")}
            env["ROBOSCOPE_BIN"] = str(recorder)
            res = subprocess.run(
                ["bash", str(script), "-m", "demo_clean"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Usage:", res.stderr)
            self.assertFalse(output.exists())

            # Missing option values fail cleanly instead of triggering `set -u` unbound variable errors.
            for bad_flag in ("-c", "--ckpt", "-m", "--mode"):
                res_bad = subprocess.run(
                    ["bash", str(script), bad_flag],
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_bad.returncode, 2)
                self.assertIn(f"{bad_flag} requires a value", res_bad.stderr)
                self.assertNotIn("unbound variable", res_bad.stderr)
                self.assertFalse(output.exists())

    def test_defaults_k1_g1_passthrough_and_autotune(self) -> None:
        repo_root = REPO_ROOT
        script = SCRIPT
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            # Leave STARVLA_DIR unset to verify default 4-level repo-root resolution.
            env = {k: v for k, v in os.environ.items() if k != "STARVLA_DIR"}
            env["ROBOSCOPE_BIN"] = str(recorder)

            res = subprocess.run(
                [
                    "bash",
                    str(script),
                    "-m",
                    "demo_clean",
                    "-c",
                    "/tmp/model.pt",
                    "--tasks",
                    "adjust_bottle,open_laptop",
                    "--episodes",
                    "10",
                ],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[:3], ["eval", "robotwin", "demo_clean"])
            self.assertEqual(argv[argv.index("--tasks") + 1], "adjust_bottle,open_laptop")
            self.assertEqual(argv[argv.index("--episodes") + 1], "10")
            self.assertEqual(argv[argv.index("--concurrency") + 1], "1")
            self.assertEqual(argv[argv.index("--replicas") + 1], "1")
            expected_policy = str(POLICY)
            self.assertTrue(Path(expected_policy).is_file())
            self.assertIn(expected_policy, argv[argv.index("--policy") + 1])

            res_auto = subprocess.run(
                ["bash", str(script), "--mode=demo_randomized", "--ckpt=/tmp/model.pt", "--autotune", "--cuda-mps"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_auto.returncode, 0, msg=res_auto.stderr)
            argv_auto = output.read_text().splitlines()
            self.assertEqual(argv_auto[:3], ["eval", "robotwin", "demo_randomized"])
            self.assertEqual(argv_auto[argv_auto.index("--checkpoint") + 1], "/tmp/model.pt")
            self.assertNotIn("--concurrency", argv_auto)
            self.assertNotIn("--replicas", argv_auto)
            self.assertIn("--cuda-mps", argv_auto)

            override_env = {**env, "CONFIG_OVERRIDE": "framework.qwenvl.base_vlm=/models/qwen a.b=1"}
            res_override = subprocess.run(
                ["bash", str(script), "-c", "/tmp/model.pt"],
                cwd=repo_root,
                env=override_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_override.returncode, 0, msg=res_override.stderr)
            argv_override = output.read_text().splitlines()
            policy_words = shlex.split(argv_override[argv_override.index("--policy") + 1])
            self.assertEqual(
                policy_words[-4:],
                ["--config-override", "framework.qwenvl.base_vlm=/models/qwen", "--config-override", "a.b=1"],
            )

    def test_detects_local_runtime_without_changing_cwd(self) -> None:
        script = SCRIPT
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            subdir = fake_repo / "work"
            (fake_repo / "robotwin").mkdir(parents=True)
            (fake_repo / "robotwin" / "benchmark-manifest.json").write_text("{}")
            subdir.mkdir(parents=True)
            recorder, output = self._make_recorder(tmp_path)

            env = {**os.environ, "STARVLA_DIR": str(fake_repo), "ROBOSCOPE_BIN": str(recorder)}
            res = subprocess.run(
                ["bash", str(script), "-m", "demo_clean", "-c", "./ckpts/model.pt", "--output-dir", "./out"],
                cwd=subdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[argv.index("--runtime") + 1], str(fake_repo / "robotwin"))
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "./ckpts/model.pt")
            self.assertEqual(argv[argv.index("--output-dir") + 1], "./out")


if __name__ == "__main__":
    unittest.main()
