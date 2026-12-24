"""Shared LIBERO environment setup and camera conventions for StarVLA evaluators."""

from pathlib import Path

import numpy as np


STEP_BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
DUMMY_ACTION = [0.0] * 6 + [-1.0]


def make_env(task, resolution, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task.language


def initial_states(suite, task_id):
    """Read the official LIBERO NumPy initial states with newer PyTorch weights-only loaders."""
    import torch

    if not hasattr(torch.serialization, "safe_globals"):
        return suite.get_task_init_states(task_id)
    # The LIBERO panel stores NumPy arrays in torch files, including float64 simulation state.
    from numpy.core.multiarray import _reconstruct

    allowed = [np.ndarray, np.dtype, type(np.dtype("float64")), type(np.dtype("float32")), _reconstruct]
    if _reconstruct.__module__ != "numpy.core.multiarray":
        allowed.append((_reconstruct, "numpy.core.multiarray._reconstruct"))
    with torch.serialization.safe_globals(allowed):
        return suite.get_task_init_states(task_id)


def reset_episode(env, initial_state, settle_steps=10):
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(settle_steps):
        observation, _, _, _ = env.step(DUMMY_ACTION)
    return observation


def camera_views(observation):
    return tuple(np.ascontiguousarray(observation[key][::-1, ::-1])
                 for key in ("agentview_image", "robot0_eye_in_hand_image"))
