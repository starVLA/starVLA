"""
In-process LIBERO evaluation for InternVL3.5 VLA checkpoints.

Loads the checkpoint through `baseframework.from_pretrained` (which dispatches
on the checkpoint's `framework.name`, e.g. InternVLPI) in the same Python
process as the LIBERO simulator and calls `predict_action` directly. Mirrors
`examples/modelExtensions/MiniCPM/eval_libero_local.py`.

Usage:
    cd /path/to/starVLA
    export PYTHONPATH=$PWD:$PYTHONPATH
    export LIBERO_HOME=/path/to/LIBERO
    export LIBERO_CONFIG_PATH=$LIBERO_HOME/libero
    export MUJOCO_GL=osmesa
    export HF_HUB_OFFLINE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    CUDA_VISIBLE_DEVICES=0 python examples/modelExtensions/InternVL/eval_libero_local.py \
      --ckpt playground/Checkpoints/internvl_run/checkpoints/steps_3000_pytorch_model.pt \
      --task-suite libero_spatial \
      --num-trials 5 \
      --results-out results/internvl_spatial.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import pathlib
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

# LIBERO ships pickled numpy init_states; PyTorch 2.6 defaults weights_only=True
# and refuses such files. We trust LIBERO, so make torch.load fall back to the
# legacy path when callers do not explicitly pass weights_only.
_original_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


torch.load = _torch_load_compat

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("eval_internvl_libero_local")


def _quat2axisangle(quat):
    """Copied from robosuite (used by LIBERO)."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _binarize_gripper_open(open_val) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    value = float(arr[0])
    bin_value = 1.0 - 2.0 * (value > 0.5)
    return np.asarray([bin_value], dtype=np.float32)


def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
    mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
    action_high = np.asarray(action_norm_stats["max"])
    action_low = np.asarray(action_norm_stats["min"])
    normalized_actions = np.clip(normalized_actions, -1, 1)
    normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
    actions = np.where(
        mask,
        0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
        normalized_actions,
    )
    return actions


def get_max_steps(task_suite: str) -> int:
    return {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }[task_suite]


@dataclasses.dataclass
class EvalArgs:
    ckpt: str
    task_suite: str = "libero_spatial"
    num_trials: int = 5
    num_steps_wait: int = 10
    seed: int = 7
    video_out: Optional[str] = None
    unnorm_key: str = "franka"
    log_per_step: bool = False
    views: int = 2
    results_out: Optional[str] = None


def run(args: EvalArgs) -> None:
    np.random.seed(args.seed)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite]()
    num_tasks = task_suite.n_tasks
    max_steps = get_max_steps(args.task_suite)
    log.info(
        f"task_suite={args.task_suite}  num_tasks={num_tasks}  max_steps={max_steps}  trials/task={args.num_trials}"
    )

    from starVLA.model.framework.base_framework import baseframework

    log.info(f"loading checkpoint: {args.ckpt}")
    start_time = time.time()
    model = baseframework.from_pretrained(args.ckpt)
    log.info(f"from_pretrained ok in {time.time() - start_time:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    if hasattr(torch.cuda, "memory_allocated"):
        log.info(f"GPU memory after move: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    log.info(f"model on {device}, hidden_size={model.qwen_vl_interface.model.config.hidden_size}")

    norm_stats = model.norm_stats[args.unnorm_key]["action"]
    chunk_size = int(getattr(model, "action_horizon", model.config.framework.action_model.action_horizon))
    log.info(f"unnorm_key={args.unnorm_key}  action_chunk_size={chunk_size}")
    log.info(f"action min: {np.asarray(norm_stats['min'])}")
    log.info(f"action max: {np.asarray(norm_stats['max'])}")

    if args.video_out:
        pathlib.Path(args.video_out).mkdir(parents=True, exist_ok=True)

    total_episodes = 0
    total_successes = 0
    per_task_results: Dict[str, Dict[str, int]] = {}
    chunk_latencies: List[float] = []

    for task_id in range(num_tasks):
        task = task_suite.get_task(task_id)
        task_description = task.language
        initial_states = task_suite.get_task_init_states(task_id)

        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
        )
        env.seed(args.seed)

        task_episodes = 0
        task_successes = 0
        log.info(f"[task {task_id + 1}/{num_tasks}] {task_description}")

        for episode_idx in range(args.num_trials):
            env.reset()
            obs = env.set_init_state(initial_states[episode_idx])

            t = 0
            step = 0
            done = False
            replay_imgs: List[np.ndarray] = []
            cached_unnorm_actions: Optional[np.ndarray] = None

            while t < max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                replay_imgs.append(img)

                gripper_q = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
                state7 = np.concatenate(
                    (
                        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1),
                        _quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32).reshape(-1),
                        gripper_q[:1],
                    )
                )
                assert state7.shape == (7,), f"unexpected state shape {state7.shape}"

                if step % chunk_size == 0:
                    images = [Image.fromarray(img.astype(np.uint8))]
                    if args.views >= 2:
                        images.append(Image.fromarray(wrist_img.astype(np.uint8)))
                    example = {
                        "image": images,
                        "lang": str(task_description),
                        "state": state7[None].astype(np.float32),
                    }
                    with torch.no_grad():
                        predict_start = time.time()
                        out = model.predict_action([example])
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        chunk_latencies.append(time.time() - predict_start)
                    normed = out["normalized_actions"][0]
                    cached_unnorm_actions = unnormalize_actions(normed, norm_stats)

                cur_action = cached_unnorm_actions[step % chunk_size]
                world_vector = cur_action[:3]
                rotation_delta = cur_action[3:6]
                gripper = _binarize_gripper_open(cur_action[6:7])
                action7 = np.concatenate([world_vector, rotation_delta, gripper], axis=0)
                obs, _, done, _ = env.step(action7.tolist())

                if args.log_per_step:
                    log.info(f"  ep{episode_idx} t={t} step={step} done={done} action={action7}")

                if done:
                    task_successes += 1
                    total_successes += 1
                    break
                t += 1
                step += 1

            task_episodes += 1
            total_episodes += 1
            log.info(
                f"  ep{episode_idx} {'SUCCESS' if done else 'fail'}  "
                f"task_sr={task_successes}/{task_episodes}  "
                f"total_sr={total_successes}/{total_episodes} "
                f"({100 * total_successes / total_episodes:.1f}%)"
            )

            if args.video_out and replay_imgs:
                import imageio

                tag = "success" if done else "failure"
                filename = pathlib.Path(args.video_out) / f"task{task_id}_ep{episode_idx}_{tag}.mp4"
                imageio.mimwrite(str(filename), replay_imgs, fps=10)

        per_task_results[task_description] = {"success": task_successes, "total": task_episodes}
        log.info(
            f"[task {task_id + 1}] FINAL "
            f"sr={task_successes}/{task_episodes} "
            f"({100 * task_successes / task_episodes:.1f}%)"
        )
        env.close()

    log.info("=" * 60)
    log.info(f"FINAL TOTAL SR: {total_successes}/{total_episodes} ({100 * total_successes / total_episodes:.1f}%)")
    log.info("Per task:")
    for task_name, result in per_task_results.items():
        success_rate = 100 * result["success"] / result["total"] if result["total"] else 0
        log.info(f"  {success_rate:5.1f}%  {result['success']:3d}/{result['total']:3d}  {task_name}")

    latency_summary = None
    if chunk_latencies:
        latency_summary = {
            "mean_s": float(np.mean(chunk_latencies)),
            "p50_s": float(np.percentile(chunk_latencies, 50)),
            "p90_s": float(np.percentile(chunk_latencies, 90)),
            "num_chunks": len(chunk_latencies),
        }
        log.info(f"action-chunk latency: {latency_summary}")

    if args.results_out:
        results = {
            "ckpt": args.ckpt,
            "task_suite": args.task_suite,
            "num_trials": args.num_trials,
            "seed": args.seed,
            "views": args.views,
            "success": total_successes,
            "episodes": total_episodes,
            "success_rate": total_successes / total_episodes if total_episodes else 0.0,
            "per_task": per_task_results,
            "chunk_latency": latency_summary,
        }
        pathlib.Path(args.results_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.results_out, "w") as f:
            json.dump(results, f, indent=2)
        log.info(f"results written to {args.results_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--task-suite", default="libero_spatial", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    )
    parser.add_argument("--num-trials", type=int, default=5)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--video-out", default=None)
    parser.add_argument("--unnorm-key", default="franka")
    parser.add_argument("--log-per-step", action="store_true")
    parser.add_argument("--views", type=int, default=2, choices=[1, 2], help="camera views fed to the policy")
    parser.add_argument("--results-out", default=None, help="write a JSON summary to this path")
    args = parser.parse_args()

    run(
        EvalArgs(
            ckpt=args.ckpt,
            task_suite=args.task_suite,
            num_trials=args.num_trials,
            num_steps_wait=args.num_steps_wait,
            seed=args.seed,
            video_out=args.video_out,
            unnorm_key=args.unnorm_key,
            log_per_step=args.log_per_step,
            views=args.views,
            results_out=args.results_out,
        )
    )


if __name__ == "__main__":
    main()
