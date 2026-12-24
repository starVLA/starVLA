"""Launchers under examples/ must find the repository root when no root is given.

Each launcher runs in a copy of examples/ with stub interpreters, so no simulator, GPU or checkpoint is needed.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CKPT = "run/checkpoints/steps_1_pytorch_model.pt"
EVAL_ARGS = ["task", "config", "setting", "0", "0", CKPT]

# Launcher (relative to examples/) -> command-line arguments.
LAUNCHERS = {
    "modelExtensions/Gemma4/run_libero_local_smoke.sh": [],
    "modelExtensions/Gemma4/submit_hpc3_libero.sh": [],
    "modelExtensions/MiniCPM/run_libero_local_smoke.sh": [],
    "modelExtensions/MiniCPM/submit_hpc3_libero.sh": [],
    "realRobots/Franka/eval_files/run_policy_server.sh": [],
    "realRobots/RoboChallenge_table30v2/eval_files/run_self_test.sh": [],
    "realRobots/RoboChallenge_table30v2/eval_files/run_test_with_mock.sh": [],
    "realRobots/UnitreeG1_WholeBody/step3_deployment/run_policy_server.sh": [CKPT],
    "realRobots/UnitreeG1_WholeBody/step3_deployment/run_starvla_eval.sh": [CKPT],
    "simBenchmarks/DOMINO/eval_files/eval.sh": EVAL_ARGS,
    "simBenchmarks/DOMINO/eval_files/run_policy_server.sh": [CKPT],
    "simBenchmarks/LIBERO-plus/eval_files/parallel_eval/eval_libero_in_one.sh": ["libero_goal", "0", "1"],
    "simBenchmarks/LIBERO-plus/eval_files/run_policy_server.sh": [],
    "simBenchmarks/LIBERO/eval_files/auto_eval_scripts/auto_eval_libero.sh": [],
    "simBenchmarks/LIBERO/eval_files/auto_eval_scripts/eval_libero_parall.sh": [CKPT, "libero_goal", "0", "6694"],
    "simBenchmarks/LIBERO/eval_files/eval_libero.sh": [],
    "simBenchmarks/LIBERO/eval_files/openpi/run_eval_pi05_libero.sh": [],
    "simBenchmarks/LIBERO/eval_files/openpi/run_eval_pi0_libero.sh": [],
    "simBenchmarks/LIBERO/eval_files/openpi/run_servers.sh": [],
    "simBenchmarks/LIBERO/eval_files/run_policy_server.sh": [],
    "simBenchmarks/LIBERO/train_files/openpi/run_pi05_libero_8gpu.sh": [],
    "simBenchmarks/MetaWorld/eval_files/eval_metaworld.sh": [],
    "simBenchmarks/MetaWorld/eval_files/run_policy_server.sh": [],
    "simBenchmarks/Robotwin/eval_files/eval.sh": EVAL_ARGS,
    "simBenchmarks/Robotwin/eval_files/run_policy_server.sh": [CKPT],
    "simBenchmarks/SimplerEnv/eval_files/run_policy_server.sh": [],
    "simBenchmarks/SimplerEnv/eval_files/start_simpler_env.sh": [],
    "simBenchmarks/VLA-Arena/eval_files/run_parallel_eval.sh": [
        *("--checkpoint", CKPT, "--vla-arena-env", ".", "--num-servers", "1", "--server-wait", "100000")
    ],
    "simBenchmarks/VLA-Arena/eval_files/run_policy_server.sh": [],
    "simBenchmarks/VLN-CE/eval_files/run_qwenvl_vlm_server.sh": [],
    "simBenchmarks/calvin/eval_files/run_policy_server.sh": [],
}

# These two only print the checkpoint directory they scan.
WIDOWX_LAUNCHERS = ["schedule_widowx_eval.sh", "summarize_widowx_all.sh"]

# Records the working directory and PYTHONPATH that a Python entry point would get.
RECORD = '#!/usr/bin/env bash\nprintf "%s\\n" "${PWD}:${PYTHONPATH:-}" >> "${LAUNCH_LOG}"\n'
STUBS = {
    **dict.fromkeys(["python", "python3", "accelerate", "srun", "uv"], RECORD),
    "conda": '#!/usr/bin/env bash\necho "${HOME}/anaconda3"\n',
    "nvidia-smi": '#!/usr/bin/env bash\necho "0, 0 MiB"\n',
    "sleep": "#!/usr/bin/env bash\nexec /bin/sleep 0.01\n",
}


class LauncherRepoRootTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.repo = self.tmp / "starVLA"
        shutil.copytree(REPO_ROOT / "examples", self.repo / "examples")

        stub_dir = self.tmp / "bin"
        stub_dir.mkdir()
        for name, text in STUBS.items():
            (stub_dir / name).write_text(text)
            (stub_dir / name).chmod(0o755)

        self._touch("anaconda3/etc/profile.d/conda.sh", "conda() { :; }\n")
        self._touch("simulator/script/eval_policy.py", "# policy_ckpt_path\n")
        self._touch("starVLA/results/Checkpoints/0415_libero4in1_WanOFT/checkpoints/steps_1.pt")

        # Built from scratch, so that an exported STARVLA_DIR cannot hide a wrong default.
        self.env = {
            "PATH": f"{stub_dir}:/usr/bin:/bin",
            "HOME": str(self.tmp),
            "TMPDIR": str(self.tmp),
            "CUDA_VISIBLE_DEVICES": "0",
            "GPU_LIST": "0",
            "LIBERO_HOME": str(self.tmp / "simulator"),
            "ROBOTWIN_PATH": str(self.tmp / "simulator"),
            "DOMINO_PATH": str(self.tmp / "simulator"),
        }

    def _touch(self, path, text=""):
        path = self.tmp / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def _run(self, launcher, args=(), **env):
        return subprocess.run(
            ["bash", str(self.repo / "examples" / launcher), *args],
            cwd=self.tmp,  # Outside the repo: some launchers do not cd, and the repo as cwd would hide a wrong root.
            env={**self.env, **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        ).stdout

    def test_entry_points_can_import_from_the_repo_root(self):
        wrong = {}
        for index, (launcher, args) in enumerate(LAUNCHERS.items()):
            log = self.tmp / f"launch_{index}.log"
            output = self._run(launcher, args, LAUNCH_LOG=str(log))
            calls = log.read_text().splitlines() if log.exists() else []
            if not calls or any(str(self.repo) not in call.split(":") for call in calls):
                wrong[launcher] = calls or output
        self.assertEqual(wrong, {})

    def test_widowx_scripts_scan_the_repo_checkpoints(self):
        for name in WIDOWX_LAUNCHERS:
            output = self._run(f"simBenchmarks/SimplerEnv/eval_files/auto_eval_scripts/auto_collect_results/{name}")
            self.assertIn(f"ROOT_BASE = {self.repo}/results/Checkpoints\n", output)


if __name__ == "__main__":
    unittest.main()
