"""Unit tests for StarVLA opt-in speed presets and default-OFF compatibility."""

from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

from starVLA.training.trainer_utils.speed_preset import (
    apply_speed_preset,
    apply_speed_preset_from_env_or_argv,
    extract_preset_from_argv,
    read_speed_preset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSpeedPreset(unittest.TestCase):
    def test_default_off_sets_no_env_vars(self):
        env: dict[str, str] = {}
        applied = apply_speed_preset_from_env_or_argv(
            ["--config_yaml", "some.yaml"], repo_root=REPO_ROOT, environ=env, quiet=True
        )
        self.assertEqual(applied, {})
        self.assertEqual(env, {})

    def test_fast_env_loads_expected_switches(self):
        env: dict[str, str] = {}
        applied = apply_speed_preset_from_env_or_argv(
            ["--speed_preset", "presets/fast.env", "--config_yaml", "some.yaml"],
            repo_root=REPO_ROOT,
            environ=env,
            quiet=True,
        )
        self.assertEqual(env["OPT_DIT_BF16"], "1")
        self.assertEqual(env["OPT_CUBLASLT_PAR_STREAMS"], "1")
        self.assertEqual(env["OPT_QWEN_TRITON_KERNELS"], "1")
        self.assertEqual(env["OPT_QWEN_VIS_TRITON"], "1")
        self.assertEqual(env["OPT_TRITON_ADAMW"], "1")
        self.assertEqual(env["OPT_CG_ZEROCOPY_GRADS"], "1")
        self.assertEqual(env["OPT_QWEN_PAD_MULT"], "8")
        self.assertEqual(env["OPT_OVERLAP_GRAD_NORM"], "0")
        self.assertEqual(len(applied), 38)

    def test_lossless_n1_preset_keeps_dit_fp32(self):
        env: dict[str, str] = {}
        applied = apply_speed_preset(
            "presets/fast_lossless_n1.env", repo_root=REPO_ROOT, environ=env, quiet=True
        )
        self.assertNotIn("OPT_DIT_BF16", env)
        self.assertEqual(env["OPT_DIT_DEDUP_KV"], "1")
        self.assertEqual(env["OPT_TRITON_ADAMW"], "1")
        self.assertEqual(env["OPT_QWEN_PAD_MULT"], "32")
        self.assertEqual(len(applied), 28)

    def test_explicit_shell_override_preserved_over_preset(self):
        env = {"STARVLA_PRESET": "presets/fast.env", "OPT_DIT_BF16": "0"}
        apply_speed_preset_from_env_or_argv([], repo_root=REPO_ROOT, environ=env, quiet=True)
        self.assertEqual(env["OPT_DIT_BF16"], "0")
        self.assertEqual(env["OPT_TRITON_ADAMW"], "1")

    def test_cli_null_overrides_env_preset(self):
        env = {"STARVLA_PRESET": "presets/fast.env"}
        applied = apply_speed_preset_from_env_or_argv(
            ["--speed_preset=null"], repo_root=REPO_ROOT, environ=env, quiet=True
        )
        self.assertEqual(applied, {})
        self.assertNotIn("OPT_DIT_BF16", env)

    def test_extract_preset_variants(self):
        self.assertEqual(extract_preset_from_argv(["--config_yaml", "a.yaml"]), (False, None))
        self.assertEqual(extract_preset_from_argv(["--speed_preset", "presets/fast.env"]), (True, "presets/fast.env"))
        self.assertEqual(extract_preset_from_argv(["--speed-preset=presets/fast.env"]), (True, "presets/fast.env"))
        with self.assertRaises(ValueError):
            extract_preset_from_argv(["--speed_preset"])

    def test_malformed_preset_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bad_name = Path(td) / "bad1.env"
            bad_name.write_text("123BAD=1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_speed_preset(bad_name)

            bad_quote = Path(td) / "bad2.env"
            bad_quote.write_text('OPT_FOO="unterminated\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_speed_preset(bad_quote)

            bad_nul = Path(td) / "bad3.env"
            bad_nul.write_bytes(b"OPT_FOO=1\x00\n")
            with self.assertRaises(ValueError):
                read_speed_preset(bad_nul)

    def test_presets_match_judged_configs_when_present(self):
        pairs = [
            ("presets/fast.env", "configs/r23.json"),
            ("presets/fast_lossless_n1.env", "configs/r16.json"),
        ]
        for preset_rel, cfg_rel in pairs:
            cfg_path = REPO_ROOT / cfg_rel
            if cfg_path.is_file():
                expected = json.loads(cfg_path.read_text(encoding="utf-8"))["env"]
                actual = read_speed_preset(REPO_ROOT / preset_rel)
                self.assertEqual(actual, expected, f"{preset_rel} must match {cfg_rel}")

    def test_modified_python_modules_compile(self):
        for rel in (
            "starVLA/training/train_starvla.py",
            "starVLA/training/trainer_utils/speed_preset.py",
            "starVLA/training/trainer_utils/triton_adamw.py",
            "starVLA/model/modules/cublaslt_linear.py",
            "starVLA/model/modules/cudagraph_runner.py",
            "starVLA/model/modules/vlm/QWen3.py",
            "starVLA/model/modules/vlm/qwen3_triton_ops.py",
            "starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py",
            "starVLA/model/modules/action_model/LayerwiseFM_ActionHeader.py",
            "starVLA/model/modules/action_model/GR00T_ActionHeader.py",
            "starVLA/model/framework/VLM4A/QwenPI_v3.py",
            "starVLA/model/framework/VLM4A/QwenGR00T.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
