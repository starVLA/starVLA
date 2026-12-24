"""StarRUA observations and task selection for the upstream LIBERO-Plus simulator.

The camera geometry, instruction conventions and per-frame noise seeds follow
PEAR's LIBERO-Plus protocol, copyright contributors to the PEAR project
(Apache-2.0, see PEAR-LICENSE and PEAR-NOTICE).
"""

import json
import re
import zlib
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from examples.simBenchmarks.LIBERO.eval_files.libero_env import camera_views, initial_states


_CATEGORY_NAMES = {
    "Background Textures": "background",
    "Robot Initial States": "robot",
    "Camera Viewpoints": "camera",
    "Language Instructions": "language",
    "Sensor Noise": "noise",
    "Objects Layout": "layout",
    "Light Conditions": "light",
}
CATEGORIES = tuple(_CATEGORY_NAMES.values())
_VIEW = re.compile(r"_view_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_initstate_\d+(?:_noise_(\d+))?$")
_SUFFIX = re.compile(r"(_view_.*|_(table|tb|light|add|language)_\d+|(_moved)?_level\d+_sample\d+)$")
_NORMAL_VIEW = (0, 0, 100, 0, 0)


@lru_cache(maxsize=1)
def _catalog():
    try:
        spec = find_spec("libero.libero")
    except ModuleNotFoundError:
        spec = None
    catalog = Path(spec.origin).parent / "benchmark/task_classification.json" if spec and spec.origin else None
    if catalog is None or not catalog.is_file():
        raise RuntimeError("Set LIBERO_PYTHON and PYTHONPATH so libero.libero resolves to the LIBERO-Plus fork.")
    return json.loads(catalog.read_text())


@lru_cache(maxsize=4)
def task_categories(suite_name):
    """Canonical zero-based variant IDs are positions in the installed benchmark's catalog."""
    entries = _catalog()[suite_name]
    if any(entry["id"] != i for i, entry in enumerate(entries, start=1)):
        raise ValueError(f"Unexpected LIBERO-Plus task numbering in {suite_name}")
    return tuple(_CATEGORY_NAMES[entry["category"]] for entry in entries)


@lru_cache(maxsize=4)
def _suite(name):
    # ImageMagick must load before robosuite imports the OpenCV shared libraries.
    import wand.api
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[name]()


def _camera_matches_axes(scene):
    """Check world +x/+y against image down/left near the task objects, within 20 degrees."""
    sim = scene.sim
    objects = []
    for name in dict.fromkeys(scene.obj_of_interest):
        if name in scene.obj_body_id:
            objects.append(sim.data.body_xpos[scene.obj_body_id[name]])
        else:
            objects.append(sim.data.site_xpos[sim.model.site_name2id(name)])
    center = np.mean(objects, axis=0)
    camera = sim.model.camera_name2id("agentview")
    rotation = sim.data.cam_xmat[camera].reshape(3, 3)
    world = np.array([center, center + [0.1, 0, 0], center + [0, 0.1, 0]])
    local = (world - sim.data.cam_xpos[camera]) @ rotation
    # Project to (row, column) in the 180-degree-rotated RGB observation.
    focal = 256.0 / np.tan(np.radians(sim.model.cam_fovy[camera]) / 2)
    pixels = focal * local[:, [1, 0]] / local[:, [2]]
    deltas = pixels[1:] - pixels[0]
    cosines = np.array([deltas[0, 0], -deltas[1, 1]]) / (np.linalg.norm(deltas, axis=1) + 1e-9)
    return bool(np.all(cosines >= np.cos(np.radians(20))))


@dataclass
class PlusTask:
    env: object
    states: object
    instruction: str
    suite: str
    name: str
    category: str
    view: tuple
    noise_id: int

    def standard_camera(self):
        return self.view == _NORMAL_VIEW or _camera_matches_axes(self.env.env)

    def views(self, observation, trial_id, native_steps):
        if self.noise_id:
            from .libero_plus_noise import SensorNoise

            seed = [7, zlib.crc32(f"{self.suite}/{self.name}".encode()), trial_id, native_steps]
            agentview = SensorNoise(self.noise_id, observation["agentview_image"], np.random.default_rng(seed)).apply()
            observation = {**observation, "agentview_image": agentview}
        return camera_views(observation)


def make_task(suite_name, task_id):
    """Build the variant scene and load the upstream initial states, before trial selection."""
    categories = task_categories(suite_name)
    if not 0 <= task_id < len(categories):
        raise ValueError(f"{suite_name}: invalid LIBERO-Plus variant ID {task_id}")
    suite = _suite(suite_name)
    task = suite.get_task(task_id)
    entry = _catalog()[suite_name][task_id]
    if entry["name"] != task.name or suite.n_tasks != len(categories):
        raise ValueError(f"{suite_name}/{task_id}: task catalog and installed LIBERO-Plus task map disagree")

    from libero.libero.envs import OffScreenRenderEnv

    category = categories[task_id]
    instruction = task.language
    if category != "language":
        # Non-language variants use the underlying task's instruction, without the perturbation suffix.
        base = _SUFFIX.sub("", task.name)
        instruction = re.sub(r"^.*?SCENE\d+_", "", base).replace("_", " ")
    match = _VIEW.search(task.name)
    view = tuple(map(int, match.groups()[:5])) if match else _NORMAL_VIEW
    noise_id = int(match[6] or 0) if match else 0
    if (category == "noise" and not 1 <= noise_id <= 50) or (category != "noise" and noise_id != 0):
        raise ValueError(f"Unexpected LIBERO-Plus noise ID in {task.name}")

    states = initial_states(suite, task_id)
    # The Plus wrapper decodes its camera, robot and noise settings from this logical filename.
    env = OffScreenRenderEnv(
        bddl_file_name=str(suite.get_task_bddl_file_path(task_id)),
        camera_heights=512,
        camera_widths=512,
        hard_reset=False,
    )
    try:
        env.noise = 0  # Apply the seeded 512px noise to each model-facing frame in views().
        env.seed(7)
        return PlusTask(env, states, instruction, suite_name, task.name, category, view, noise_id)
    except BaseException:
        env.close()
        raise
