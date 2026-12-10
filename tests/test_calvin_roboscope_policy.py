# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for the RoboScope Kit CALVIN Policy adapter and launcher."""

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

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/calvin/eval_calvin_roboscope.sh"
POLICY = REPO_ROOT / "examples/modelExtensions/RoboScope-Kit/calvin/roboscope_calvin_policy.py"


def _fake_roboscope_kit() -> types.ModuleType:
    mod = types.ModuleType("roboscope_kit")

    class BenchmarkName(str, Enum):
        CALVIN = "calvin"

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
    name = "_roboscope_calvin_policy"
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


class RoboscopeCalvinPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _import_policy_module()

    def setUp(self) -> None:
        _FakeWrapper.init_calls = []
        _FakeWrapper.predict_calls = []
        _FakeWrapper.next_actions = None

    def test_load_and_act_match_eval_calvin_preprocessing(self) -> None:
        fake_wrapper_mod = types.ModuleType("deployment.model_server.policy_wrapper")
        fake_wrapper_mod.PolicyServerWrapper = _FakeWrapper

        # Return 10 steps even though metadata action_chunk_size is 8 to verify [:chunk_size] truncation.
        raw_chunk = np.zeros((1, 10, 7), dtype=np.float64)
        raw_chunk[0, :, :6] = np.linspace(-0.5, 0.5, 60).reshape(10, 6)
        raw_chunk[0, :8, 6] = [-1.0, -0.2, 0.0, 1e-6, 0.2, 0.9, -1e-6, 1.0]
        _FakeWrapper.next_actions = raw_chunk

        rng = np.random.default_rng(0)
        static = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
        gripper = rng.integers(0, 256, size=(84, 84, 3), dtype=np.uint8)

        policy = self.module.StarVLACalvinPolicy(
            device="cpu", use_bf16=False, unnorm_key="franka", config_overrides=["a=1"]
        )
        benchmark = types.SimpleNamespace(
            name="calvin", suite="task_D_D", default_action_representation="calvin.relative-v1"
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
                "config_overrides": ["a=1"],
            },
        )
        self.assertEqual(caps.supported_benchmarks, (self.module.BenchmarkName.CALVIN,))
        self.assertEqual(caps.required_features, ("images.static", "images.gripper", "language.instruction"))
        self.assertEqual(caps.supported_action_chunk_sizes, (8,))
        self.assertEqual(caps.action_representations, {self.module.BenchmarkName.CALVIN: "calvin.relative-v1"})

        obs = types.SimpleNamespace(
            episode_id="sequence-0000-subtask-00-open_drawer",
            step=0,
            features={
                "images.static": static,
                "images.gripper": gripper,
                "state.proprioception": np.zeros(15, dtype=np.float32),
                "language.instruction": "pull the handle to open the drawer",
            },
        )
        chunk = policy.act(obs)
        self.assertEqual(chunk.actions.shape, (8, 7))
        self.assertEqual(chunk.actions.dtype, np.float32)
        np.testing.assert_array_equal(chunk.actions[:, :6], raw_chunk[0, :8, :6].astype(np.float32))
        # eval_calvin.py rollout(): action[-1] = 1 if action[-1] > 0 else -1.
        np.testing.assert_array_equal(
            chunk.actions[:, 6], np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        )

        call = _FakeWrapper.predict_calls[0]
        sent = call["examples"][0]
        # eval_calvin.py: image_tools.resize_with_pad(..., 224, 224), i.e. PIL bilinear for square views.
        np.testing.assert_array_equal(
            sent["image"][0], np.asarray(Image.fromarray(static).resize((224, 224), Image.BILINEAR))
        )
        np.testing.assert_array_equal(
            sent["image"][1], np.asarray(Image.fromarray(gripper).resize((224, 224), Image.BILINEAR))
        )
        self.assertEqual(set(sent), {"image", "lang"})
        self.assertEqual(sent["lang"], "pull the handle to open the drawer")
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


class CalvinEvalLauncherTest(unittest.TestCase):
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

    def test_launcher_defaults_flags_and_missing_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder, output = self._make_recorder(Path(tmp))
            # Leave STARVLA_DIR unset to verify default 4-level repo-root resolution.
            base_env = {k: v for k, v in os.environ.items() if k not in ("STARVLA_DIR", "CKPT", "CALVIN_SUITE")}
            base_env["ROBOSCOPE_BIN"] = str(recorder)

            res_missing = self._run(base_env)
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("CKPT is required", res_missing.stderr)
            self.assertFalse(output.exists())

            env = {
                **base_env,
                "CKPT": "/tmp/model.pt",
                "NUM_SEQUENCES": "100",
                "UNNORM_KEY": "franka",
                "USE_BF16": "0",
                "CONFIG_OVERRIDE": "framework.qwenvl.base_vlm=/models/Qwen2.5-VL-3B-Instruct-Action a.b=1",
            }
            res = self._run(env, "--cuda-mps")
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[:3], ["eval", "calvin", "task_D_D"])
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "/tmp/model.pt")
            self.assertEqual(argv[argv.index("--concurrency") + 1], "1")
            self.assertEqual(argv[argv.index("--replicas") + 1], "1")
            self.assertEqual(argv[argv.index("--episodes") + 1], "100")
            self.assertIn("--cuda-mps", argv)
            policy_arg = argv[argv.index("--policy") + 1]
            self.assertTrue(POLICY.is_file())
            self.assertIn(str(POLICY), policy_arg)
            self.assertIn("--no-bf16", policy_arg)
            self.assertIn("--unnorm-key franka", policy_arg)
            self.assertIn(
                "--config-override framework.qwenvl.base_vlm=/models/Qwen2.5-VL-3B-Instruct-Action", policy_arg
            )
            self.assertIn("--config-override a.b=1", policy_arg)

            res_abc = self._run({**env, "CALVIN_SUITE": "task_ABC_D"})
            self.assertEqual(res_abc.returncode, 0, msg=res_abc.stderr)
            self.assertEqual(output.read_text().splitlines()[:3], ["eval", "calvin", "task_ABC_D"])

            # AUTOTUNE=1 and --quick-test both omit default --concurrency/--replicas.
            for extra_env, extra_args in (({"AUTOTUNE": "1"}, []), ({"AUTOTUNE": "0"}, ["--quick-test"])):
                r = self._run({**env, **extra_env}, *extra_args)
                self.assertEqual(r.returncode, 0, msg=r.stderr)
                got = output.read_text().splitlines()
                self.assertNotIn("--concurrency", got)
                self.assertNotIn("--replicas", got)

    def test_launcher_detects_local_runtime_without_changing_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_repo = tmp_path / "repo"
            subdir = fake_repo / "work"
            (fake_repo / "calvin").mkdir(parents=True)
            (fake_repo / "calvin" / "benchmark-manifest.json").write_text("{}")
            subdir.mkdir(parents=True)
            recorder, output = self._make_recorder(tmp_path)

            env = {
                **os.environ,
                "STARVLA_DIR": str(fake_repo),
                "ROBOSCOPE_BIN": str(recorder),
                "CKPT": "./ckpts/model.pt",
                "OUTPUT_DIR": "./out",
            }
            res = self._run(env, cwd=subdir)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            argv = output.read_text().splitlines()
            self.assertEqual(argv[argv.index("--runtime") + 1], str(fake_repo / "calvin"))
            self.assertEqual(argv[argv.index("--checkpoint") + 1], "./ckpts/model.pt")
            self.assertEqual(argv[argv.index("--output-dir") + 1], "./out")


if __name__ == "__main__":
    unittest.main()
