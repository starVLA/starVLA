"""Resolve LIBERO-Pro perturbations using the upstream simulator's task registry."""

from pathlib import Path
import pickle

from examples.simBenchmarks.LIBERO.eval_files.libero_env import initial_states, make_env


PERTURBATIONS = ("none", "lan", "object", "swap", "task")


def load_task(suite_name, perturbation, task_id):
    """Return the seeded environment, raw task instruction, and official initial states."""
    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark_dict
    from libero.libero.envs.bddl_utils import get_problem_info

    if perturbation not in PERTURBATIONS:
        raise ValueError(f"Unknown LIBERO-Pro perturbation {perturbation!r}, expected one of {PERTURBATIONS}")
    registry = get_benchmark_dict()
    name = suite_name if perturbation == "none" else f"{suite_name}_{perturbation}"
    if f"{suite_name}_lan" not in registry or name not in registry:
        raise ValueError(f"The installed libero registry lacks Pro variants for {suite_name!r}. "
                         "Set LIBERO_PYTHON to the LIBERO-Pro environment.")
    suite = registry[name]()
    if not 0 <= task_id < suite.n_tasks:
        raise ValueError(f"Task {task_id} is outside the {suite.n_tasks} tasks in {name}")
    task = suite.get_task(task_id)
    bddl = Path(suite.get_task_bddl_file_path(task_id))
    init = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    for path in (bddl, init):
        if not path.is_file():
            raise FileNotFoundError(f"Missing LIBERO-Pro task asset {path}. Check LIBERO_CONFIG_PATH and the Pro assets.")

    # The filenames stay the same for paraphrases and replacement goals.
    instruction = task.language
    if perturbation in ("lan", "task"):
        instruction = get_problem_info(str(bddl))["language_instruction"]
        if not instruction.strip():
            raise ValueError(f"Missing LIBERO-Pro instruction in {bddl}")
    try:
        states = initial_states(suite, task_id)
    except pickle.UnpicklingError as error:
        raise ValueError(
            f"Unable to read {init}. The official Pro states use NumPy pickle protocol 4. "
            "Use a compatible simulator Python, such as PyTorch 2.5.1, for LIBERO_PYTHON."
        ) from error
    if len(states) != 50:
        raise ValueError(f"Expected 50 LIBERO-Pro initial states in {init}, found {len(states)}")
    env, _ = make_env(task, resolution=512, seed=7)
    return env, instruction, states
