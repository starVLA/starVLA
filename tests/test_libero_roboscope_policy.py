# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for the RoboScope Kit LIBERO Policy adapter and launcher."""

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

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/libero/eval_libero_roboscope.sh"
POLICY = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/libero/roboscope_libero_policy.py"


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
    name = "_roboscope_libero_policy"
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
        self.metadata = {"action_chunk_size": 8}

    def predict_action(self, examples, unnorm_key=None, **kwargs):
        type(self).predict_calls.append({"examples": examples, "unnorm_key": unnorm_key, "kwargs": kwargs})
        actions = type(self).next_actions
        if actions is None:
            actions = np.zeros((1, 8, 7), dtype=np.float32)
        return {"actions": actions}


class RoboscopeLiberoPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _import_policy_module()

    def setUp(self) -> None:
        _FakeWrapper.init_calls = []
        _FakeWrapper.predict_calls = []
        _FakeWrapper.next_actions = None

    def test_load_and_act_parity_and_truncation(self) -> None:
        fake_wrapper_mod = types.ModuleType("deployment.model_server.policy_wrapper")
        fake_wrapper_mod.PolicyServerWrapper = _FakeWrapper

        # Return 10 steps even though metadata action_chunk_size is 8 to verify [:chunk_size] truncation.
        raw_chunk = np.zeros((1, 10, 7), dtype=np.float64)
        raw_chunk[0, :, :6] = 0.25
        raw_chunk[0, :8, 6] = [0.0, 0.25, 0.5, 0.5001, 0.8, 1.0, 0.4999, 0.6]
        _FakeWrapper.next_actions = raw_chunk

        rng = np.random.default_rng(0)
        raw_primary = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        raw_wrist = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        override = "framework.action_model.diffusion_model_cfg.use_canonical_forward=false"

        policy = self.module.StarVLALiberoPolicy(
            device="cpu", use_bf16=False, unnorm_key="franka", config_overrides=[override]
        )
        benchmark = types.SimpleNamespace(
            name="libero", suite="libero_goal", default_action_representation="libero.delta-eef-v1"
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
                "unnorm_key": "franka",
                "config_overrides": [override],
            },
        )
        self.assertEqual(caps.supported_benchmarks, (self.module.BenchmarkName.LIBERO,))
        self.assertEqual(caps.required_features, ("images.primary", "images.wrist", "language.instruction"))
        self.assertEqual(caps.supported_action_chunk_sizes, (8,))

        obs = types.SimpleNamespace(
            episode_id="ep-0",
            step=0,
            features={
                "images.primary": raw_primary,
                "images.wrist": raw_wrist,
                "language.instruction": "pick up the black bowl",
            },
        )
        chunk = policy.act(obs)
        self.assertEqual(chunk.actions.shape, (8, 7))
        self.assertEqual(chunk.actions.dtype, np.float32)
        np.testing.assert_array_equal(
            chunk.actions[:, 6],
            np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        )
        call = _FakeWrapper.predict_calls[0]
        np.testing.assert_array_equal(
            call["examples"][0]["image"][0], np.asarray(Image.fromarray(raw_primary).resize((224, 224), Image.BILINEAR))
        )
        np.testing.assert_array_equal(
            call["examples"][0]["image"][1], np.asarray(Image.fromarray(raw_wrist).resize((224, 224), Image.BILINEAR))
        )
        self.assertEqual(call["examples"][0]["lang"], "pick up the black bowl")
        self.assertEqual(call["unnorm_key"], "franka")
        self.assertEqual(call["kwargs"], {"do_sample": False, "use_ddim": True, "num_ddim_steps": 10})

    def test_main_cli_flags_and_chdir_to_repo_root(self) -> None:
        captured = {}
        with (
            mock.patch.object(self.module, "run", side_effect=lambda p: captured.setdefault("policy", p)),
            mock.patch.object(self.module.os, "chdir") as mock_chdir,
        ):
            self.module.main(
                ["--no-bf16", "--unnorm-key", "franka", "--config-override", "a=1", "--config-override", "b=2"]
            )
        self.assertEqual(self.module.REPO_ROOT, REPO_ROOT)
        mock_chdir.assert_called_once_with(self.module.REPO_ROOT)
        policy = captured["policy"]
        self.assertFalse(policy.use_bf16)
        self.assertEqual(policy.unnorm_key, "franka")
        self.assertEqual(policy.config_overrides, ["a=1", "b=2"])


class LiberoEvalLauncherTest(unittest.TestCase):
    def _make_recorder(self, tmp_dir: Path) -> tuple[Path, Path]:
        recorder = tmp_dir / "fake_roboscope"
        output = tmp_dir / "argv.txt"
        recorder.write_text(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                printf '%s\\n' "$@" > {str(output)!r}
                """))
        recorder.chmod(recorder.stat().st_mode | stat.S_IXUSR)
        return recorder, output

    def test_launcher_flags_validation_and_missing_ckpt(self) -> None:
        repo_root = REPO_ROOT
        script = SCRIPT
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            # Leave STARVLA_DIR unset to verify default 4-level repo-root resolution.
            base_env = {k: v for k, v in os.environ.items() if k != "STARVLA_DIR"}
            base_env["ROBOSCOPE_BIN"] = str(recorder)

            # Missing CKPT fails fast without invoking roboscope.
            res_missing = subprocess.run(
                ["bash", str(script)], cwd=repo_root, env=base_env, capture_output=True, text=True, check=False
            )
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("CKPT is required", res_missing.stderr)
            self.assertFalse(output.exists())

            # Invalid USE_CANONICAL_FORWARD is rejected with exit 2 without invoking roboscope.
            env_bad = {**base_env, "CKPT": "/tmp/model.pt", "USE_CANONICAL_FORWARD": "flase"}
            res_bad = subprocess.run(
                ["bash", str(script)], cwd=repo_root, env=env_bad, capture_output=True, text=True, check=False
            )
            self.assertEqual(res_bad.returncode, 2)
            self.assertFalse(output.exists())

            # Default K1/G1 + suites + episodes + config override + extra flags.
            env = {
                **base_env,
                "CKPT": "/tmp/model.pt",
                "TASK_SUITE_NAME": "libero_goal libero_10",
                "NUM_TRIALS_PER_TASK": "10",
                "USE_CANONICAL_FORWARD": "false",
            }
            res = subprocess.run(
                ["bash", str(script), "--cuda-mps"], cwd=repo_root, env=env, capture_output=True, text=True, check=False
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[:4], ["eval", "libero", "libero_goal", "libero_10"])
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "/tmp/model.pt")
            self.assertEqual(argv[argv.index("--concurrency") + 1], "1")
            self.assertEqual(argv[argv.index("--replicas") + 1], "1")
            self.assertEqual(argv[argv.index("--episodes") + 1], "10")
            self.assertIn("--cuda-mps", argv)
            policy_arg = argv[argv.index("--policy") + 1]
            expected_policy = str(POLICY)
            self.assertTrue(Path(expected_policy).is_file())
            self.assertIn(expected_policy, policy_arg)
            self.assertIn(
                "--config-override framework.action_model.diffusion_model_cfg.use_canonical_forward=false", policy_arg
            )

            # AUTOTUNE=1 and --quick-test both omit default --concurrency/--replicas.
            for extra_env, extra_args in (({"AUTOTUNE": "1"}, []), ({"AUTOTUNE": "0"}, ["--quick-test"])):
                r = subprocess.run(
                    ["bash", str(script), *extra_args],
                    cwd=repo_root,
                    env={**env, **extra_env},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, msg=r.stderr)
                got = output.read_text().splitlines()
                self.assertNotIn("--concurrency", got)
                self.assertNotIn("--replicas", got)

            # CONFIG_OVERRIDE forwards space-separated KEY=VALUE overrides alongside USE_CANONICAL_FORWARD.
            override_env = {**env, "CONFIG_OVERRIDE": "framework.qwenvl.base_vlm=/models/qwen a.b=1"}
            res_override = subprocess.run(
                ["bash", str(script)], cwd=repo_root, env=override_env, capture_output=True, text=True, check=False
            )
            self.assertEqual(res_override.returncode, 0, msg=res_override.stderr)
            argv_override = output.read_text().splitlines()
            policy_words = shlex.split(argv_override[argv_override.index("--policy") + 1])
            self.assertEqual(
                policy_words[-6:],
                [
                    "--config-override",
                    "framework.action_model.diffusion_model_cfg.use_canonical_forward=false",
                    "--config-override",
                    "framework.qwenvl.base_vlm=/models/qwen",
                    "--config-override",
                    "a.b=1",
                ],
            )

    def test_launcher_detects_local_runtime_without_changing_cwd(self) -> None:
        script = SCRIPT
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            subdir = fake_repo / "work"
            (fake_repo / "libero").mkdir(parents=True)
            (fake_repo / "libero" / "benchmark-manifest.json").write_text("{}")
            subdir.mkdir(parents=True)
            recorder, output = self._make_recorder(tmp_path)

            env = {
                **os.environ,
                "STARVLA_DIR": str(fake_repo),
                "ROBOSCOPE_BIN": str(recorder),
                "CKPT": "./ckpts/model.pt",
                "OUTPUT_DIR": "./out",
            }
            res = subprocess.run(["bash", str(script)], cwd=subdir, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[argv.index("--runtime") + 1], str(fake_repo / "libero"))
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "./ckpts/model.pt")
            self.assertEqual(argv[argv.index("--output-dir") + 1], "./out")


if __name__ == "__main__":
    unittest.main()
