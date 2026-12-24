"""Resolve benchmark manifests and CLI selectors into explicit LIBERO episodes."""

from itertools import product
import json
from pathlib import Path
import re
from typing import NamedTuple


DEFAULT_SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
# These are identifiers in published JSON manifests. They are never imported.
MANIFEST_CLASSES = {
    "libero": "pear.envs.libero.env.LiberoEnv",
    "libero_plus": "pear.envs.libero_plus.env.LiberoPlusEnv",
    "libero_pro": "pear.envs.libero_pro.env.LiberoProEnv",
}


class Episode(NamedTuple):
    suite: str
    variant: str | None
    task_id: int
    trial_id: int


def _indices(value, size):
    if isinstance(value, list):
        return [index for item in value for index in _indices(item, size)]
    indices = []
    for part in str(value).split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if match is None:
            raise ValueError(f"Invalid index or inclusive range: {part!r}")
        start, end = int(match[1]), int(match[2] or match[1])
        if end < start or end >= size:
            raise ValueError(f"Invalid index range {part} for a panel of size {size}")
        indices.extend(range(start, end + 1))
    return indices


def _names(value, allowed):
    names = [part.strip() for part in value.split(",")] if isinstance(value, str) else list(value)
    if not names or any(name not in allowed for name in names):
        raise ValueError(f"Choose from {', '.join(allowed)}. Received {value!r}")
    return names


def _plus_episodes(name, group):
    from .libero_plus import CATEGORIES, task_categories

    categories = task_categories(name)
    allowed = _names(group.get("category", CATEGORIES), CATEGORIES)
    trials = _indices(group.get("trial_id", 0), 50)
    if "task_id" in group:
        tasks = _indices(group["task_id"], len(categories))
    else:
        tasks = [i for i, kind in enumerate(categories) if kind in allowed]
    for task_id in tasks:
        kind = categories[task_id]
        if kind not in allowed:
            raise ValueError(f"Plus task {name}/{task_id} belongs to {kind}, outside the requested categories")
        if kind == "layout" and any(trials):
            raise ValueError(f"Plus layout task {name}/{task_id} has only trial 0")
        for trial in trials:
            yield Episode(name, kind, task_id, trial)


def _group_episodes(benchmark, group):
    variant_key = {"libero_plus": "category", "libero_pro": "perturbation"}.get(benchmark)
    if not isinstance(group, dict):
        raise ValueError("Each LIBERO manifest group must be an object")
    unexpected = set(group) - {"suite", "task_id", "trial_id", variant_key}
    if unexpected:
        raise ValueError(f"Unsupported {benchmark} episode fields: {', '.join(sorted(unexpected))}")
    supported = (*DEFAULT_SUITES, "libero_90") if benchmark == "libero" else DEFAULT_SUITES
    for name in _names(group["suite"], supported):
        if benchmark == "libero_plus":
            yield from _plus_episodes(name, group)
            continue
        variants = [None]
        if benchmark == "libero_pro":
            from .libero_pro import PERTURBATIONS

            variants = _names(group.get("perturbation", PERTURBATIONS), PERTURBATIONS)
        task_count = 90 if name == "libero_90" else 10
        tasks = _indices(group["task_id"], task_count) if "task_id" in group else range(task_count)
        trials = _indices(group["trial_id"], 50) if "trial_id" in group else range(50)
        for variant, task, trial in product(variants, tasks, trials):
            yield Episode(name, variant, task, trial)


def build_panel(benchmark, suite=None, task_ids=None, trial_ids=None, manifests=(), *, category=None, perturbation=None):
    manifest_class = MANIFEST_CLASSES[benchmark]
    selectors = {"suite": suite, "task_id": task_ids, "trial_id": trial_ids, "category": category,
                 "perturbation": perturbation}
    group = {key: value for key, value in selectors.items() if value is not None}
    groups = []
    if manifests:
        if group:
            raise ValueError("Choose a manifest or explicit suite, variant, task and trial selectors")
        for path in manifests:
            manifest = json.loads(Path(path).read_text())
            if not isinstance(manifest, dict) or "env" not in manifest:
                raise ValueError(f"{path}: expected a LIBERO manifest object with an env field")
            if manifest.get("env_class", manifest_class) != manifest_class:
                raise ValueError(f"{path}: manifest belongs to a different benchmark than {benchmark}")
            entries = manifest["env"]
            groups.extend(entries if isinstance(entries, list) else [entries])
    else:
        group.setdefault("suite", DEFAULT_SUITES)
        groups = [group]
    episodes = [episode for group in groups for episode in _group_episodes(benchmark, group)]
    if not episodes or len(episodes) != len(set(episodes)):
        raise ValueError("Episode selection is empty or contains duplicates")
    return episodes


def selected_episodes(suite=None, task_ids=None, trial_ids=None, manifests=()):
    """Return the standard LIBERO (suite, task, trial) coordinates."""
    return [(e.suite, e.task_id, e.trial_id) for e in build_panel("libero", suite, task_ids, trial_ids, manifests)]
