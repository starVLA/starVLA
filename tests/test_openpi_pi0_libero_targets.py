"""The PI0 LIBERO launcher must train on targets that the PI0 LIBERO eval client can decode."""

import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from PIL import Image

from examples.simBenchmarks.LIBERO.eval_files.openpi.pi_libero_common import (
    load_dataset_statistics,
    normalize_openpi_value,
    postprocess_openpi_actions,
)
from starVLA.dataloader import build_dataloader
from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
from starVLA.training.trainer_utils.config_tracker import wrap_config
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILES = REPO_ROOT / "examples/simBenchmarks/LIBERO/train_files"
NUM_FRAMES = 80


def _launcher_config(tmp_path):
    """Run the launcher with a stub `accelerate` and build the config that train_starvla.py would use."""
    stub = tmp_path / "bin/accelerate"
    stub.parent.mkdir()
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$ACCELERATE_ARGS"\n')
    stub.chmod(0o755)
    env = {
        "PATH": f"{stub.parent}:{os.environ['PATH']}",
        "ACCELERATE_ARGS": str(tmp_path / "accelerate_args"),
        "DATA_ROOT": str(tmp_path / "data"),
        "RUN_ROOT_DIR": str(tmp_path / "runs"),
    }
    subprocess.run(["bash", str(TRAIN_FILES / "openpi/run_pi0_libero_8gpu.sh")], env=env, check=True)

    args = (tmp_path / "accelerate_args").read_text().splitlines()
    args = args[args.index("starVLA/training/train_starvla.py") + 1 :]
    cli_cfg = OmegaConf.from_dotlist(normalize_dotlist_args(args))
    cfg = OmegaConf.merge(OmegaConf.load(REPO_ROOT / cli_cfg.config_yaml), cli_cfg)
    cfg.output_dir = str(tmp_path / "runs" / cfg.run_id)
    return wrap_config(cfg)


def _write_libero_dataset(root, seed):
    """Write one episode with the LIBERO layout: absolute 8-D state, 7-D delta EEF action, open=1."""
    rng = np.random.default_rng(seed)
    offset = np.array([-0.1, 0.05, 1.0, 3.0, 0.2, -0.1, 0.02, -0.02])
    state = (offset + rng.normal(0, 0.01, (NUM_FRAMES, 8)).cumsum(axis=0)).astype(np.float32)
    action = rng.uniform(-0.5, 0.5, (NUM_FRAMES, 7)).astype(np.float32)
    action[:, 6] = np.arange(NUM_FRAMES) // 20 % 2

    png = io.BytesIO()
    Image.new("RGB", (8, 8)).save(png, "PNG")
    frames = [{"bytes": png.getvalue(), "path": None}] * NUM_FRAMES
    image_keys = ["observation.images.image", "observation.images.wrist_image"]
    table = {"observation.state": list(state), "action": list(action), "task_index": [0] * NUM_FRAMES}
    table.update({key: frames for key in image_keys})
    image_feature = {"shape": [8, 8, 3], "names": ["height", "width", "channel"]}
    info = {
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "",
        "chunks_size": 1000,
        "fps": 10,
        "total_videos": 0,
        "features": {key: image_feature for key in image_keys},
    }

    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame(table).to_parquet(root / "data/chunk-000/episode_000000.parquet")
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/modality.json").write_text((TRAIN_FILES / "modality.json").read_text())
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick up the bowl"}))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": NUM_FRAMES}))
    return state, action


def test_pi0_launcher_trains_on_targets_the_eval_client_decodes(tmp_path):
    cfg = _launcher_config(tmp_path)
    vla_cfg = cfg.datasets.vla_data
    for seed, (name, _, _) in enumerate(DATASET_NAMED_MIXTURES[vla_cfg.data_mix]):
        state, action = _write_libero_dataset(Path(vla_cfg.data_root_dir) / name, seed)

    mixture = build_dataloader(cfg, vla_cfg.dataset_py).dataset
    stats = load_dataset_statistics(Path(cfg.output_dir) / "dataset_statistics.json", "PI0")

    for start in (0, 25, NUM_FRAMES - 3):
        sample = mixture.datasets[-1][start]
        client_state = normalize_openpi_value(state[start], stats["state"], use_quantile_norm=False)
        np.testing.assert_allclose(sample["state"][0], client_state, atol=5e-3)

        # A model that reproduces its training target exactly must replay the recorded actions.
        # "openpi" keeps the gripper value; "starvla" would only add the binarization for the simulator.
        decoded = postprocess_openpi_actions(sample["action"], state[start], stats, "PI0", "openpi")
        recorded = action[np.minimum(start + np.arange(len(decoded)), NUM_FRAMES - 1)]
        np.testing.assert_allclose(decoded, recorded, atol=5e-3)
        assert len(decoded) == cfg.framework.action_horizon
