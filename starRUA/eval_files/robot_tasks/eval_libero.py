"""Evaluate a StarRUA checkpoint in the StarVLA LIBERO environment."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache, partial
from itertools import groupby
import json
import os
from pathlib import Path
import re
import sys

from .libero_episodes import MANIFEST_CLASSES, build_panel, selected_episodes as selected_episodes
from .policy_process import open_policy
from .starrua_libero_control import execute_action, robot_state


@lru_cache(maxsize=5)
def _standard_suite(name):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[name]()
    if suite.n_tasks != (90 if name == "libero_90" else 10):
        raise ValueError(f"Expected standard {name}. Check the LIBERO fork in LIBERO_PYTHON.")
    return suite


def _load_task(benchmark, name, variant, task_id):
    if benchmark == "libero_plus":
        from .libero_plus import make_task

        task = make_task(name, task_id)
        return task.env, task.instruction, task.states, task
    if benchmark == "libero_pro":
        from .libero_pro import load_task

        env, instruction, states = load_task(name, variant, task_id)
        return env, instruction, states, None

    from examples.simBenchmarks.LIBERO.eval_files.libero_env import initial_states, make_env

    suite = _standard_suite(name)
    states = initial_states(suite, task_id)
    env, instruction = make_env(suite.get_task(task_id), resolution=512, seed=7)
    return env, instruction, states, None


def run_episode(env, initial_state, instruction, predict, max_steps, max_turns, *, plus_task=None, trial_id=0):
    from examples.simBenchmarks.LIBERO.eval_files.libero_env import camera_views, reset_episode

    observation = reset_episode(env, initial_state)
    # Training descriptions use the left/right convention of the rotated views.
    oriented = re.sub(r"\b(left|right)\b", lambda m: "right" if m[0] == "left" else "left", instruction)
    standard_camera = plus_task is None or plus_task.standard_camera()
    if not standard_camera:
        predict = partial(predict, standard_camera=False)
    turns = []
    steps = 0
    success = False
    stop = "turn_limit"
    for turn in range(max_turns):
        state = robot_state(env, observation)
        views = camera_views(observation) if plus_task is None else plus_task.views(observation, trial_id, steps)
        result = predict(state, views, oriented if turn == 0 else None)
        entry = {"state": state, **result}
        turns.append(entry)
        if "stop_reason" in result:
            stop = result["stop_reason"]
            break
        observation, count, success, outcome = execute_action(env, observation, result["action"], max_steps - steps)
        steps += count
        entry.update(native_steps=count, outcome=outcome)
        if success:
            stop = "success"
            break
        if steps >= max_steps:
            stop = "step_limit"
            break
    return {
        "instruction": oriented, "standard_camera": bool(standard_camera), "success": bool(success),
        "stop_reason": stop, "native_steps": steps, "turns": turns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(MANIFEST_CLASSES), default="libero")
    parser.add_argument("--category", help="LIBERO-Plus category or comma-separated categories")
    parser.add_argument("--perturbation", help="LIBERO-Pro perturbation or comma-separated perturbations")
    parser.add_argument("--model", default=os.environ.get("MODEL"), help="Exported StarRUA Hugging Face checkpoint")
    parser.add_argument("--run", type=Path, default=os.environ.get("RUN"), help="Directory for the episode log and summary")
    parser.add_argument("--suite", help="Benchmark suite or comma-separated suites (default: four standard suites)")
    parser.add_argument("--task-ids", help="Comma-separated task IDs or inclusive ranges")
    parser.add_argument("--trial-ids", help="Comma-separated trial IDs or inclusive ranges")
    parser.add_argument("--episodes", default=os.environ.get("EPISODES"), help="Comma-separated LIBERO JSON manifests")
    parser.add_argument("--policy-python", default=os.environ.get("POLICY_PYTHON", sys.executable))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample", action="store_true", help="Sample at temperature 1.0 and top-p 0.95")
    parser.add_argument("--seed", type=int, default=7, help="Model sampling seed (LIBERO uses seed 7 for its initial states)")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-context-tokens", type=int)
    parser.add_argument("--max-turns", type=int, help="Optional cap on model decisions per trial")
    parser.add_argument("--max-steps", type=int, help="Optional cap on simulator steps within the suite budget")
    args = parser.parse_args()
    if not args.model or args.run is None:
        parser.error("Set MODEL and RUN or supply --model and --run")
    for name in ("max_new_tokens", "max_context_tokens", "max_turns", "max_steps"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    try:
        episodes = build_panel(args.benchmark, args.suite, args.task_ids, args.trial_ids,
                               args.episodes.split(",") if args.episodes else (),
                               category=args.category, perturbation=args.perturbation)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    from examples.simBenchmarks.LIBERO.eval_files.libero_env import STEP_BUDGET

    args.run.mkdir(parents=True, exist_ok=True)
    log_path, summary_path = args.run / "episodes.jsonl", args.run / "summary.json"
    if log_path.exists() or summary_path.exists():
        parser.error("This directory already contains evaluation results. Choose a fresh RUN.")
    options = dict(model_path=args.model, device=args.device, max_new_tokens=args.max_new_tokens,
                   max_context_tokens=args.max_context_tokens, sample=args.sample, seed=args.seed)
    counts, successes = Counter(), Counter()
    variant_counts, variant_successes = Counter(), Counter()
    variant_field = "category" if args.benchmark == "libero_plus" else "perturbation"
    # Check the simulator fork and its assets before loading the policy weights.
    with ExitStack() as run:
        predict = None
        for (name, variant, task_id), trials in groupby(episodes, key=lambda e: (e.suite, e.variant, e.task_id)):
            env, instruction, states, plus_task = _load_task(args.benchmark, name, variant, task_id)
            try:
                if predict is None:
                    predict = run.enter_context(open_policy(args.policy_python, options))
                    log = run.enter_context(log_path.open("x"))
                max_steps = min(STEP_BUDGET[name], args.max_steps or STEP_BUDGET[name])
                for episode in trials:
                    trial = episode.trial_id
                    if trial >= len(states):
                        raise ValueError(f"{episode}: this task provides only {len(states)} initial states")
                    record = run_episode(env, states[trial], instruction, predict, max_steps, args.max_turns or max_steps,
                                         plus_task=plus_task, trial_id=trial)
                    record.update(benchmark=args.benchmark, suite=name, task_id=task_id, trial_id=trial)
                    if variant is not None:
                        record[variant_field] = variant
                        variant_counts[variant] += 1
                        variant_successes[variant] += record["success"]
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    counts[name] += 1
                    successes[name] += record["success"]
                    print(f"{args.benchmark}/{variant or name} {name}/{task_id}/{trial}: {record['stop_reason']} "
                          f"({record['native_steps']} steps)", flush=True)
            finally:
                env.close()

    def score(wins, total):
        return {"successes": wins, "episodes": total, "success_rate": wins / total}

    summary = {
        "backend": "starvla", "benchmark": args.benchmark, "model": args.model,
        "sample": args.sample, "seed": args.seed, "max_steps": args.max_steps, "max_turns": args.max_turns,
        "max_new_tokens": args.max_new_tokens, "max_context_tokens": args.max_context_tokens,
        **score(sum(successes.values()), len(episodes)),
        "suites": {name: score(successes[name], total) for name, total in counts.items()},
    }
    if variant_counts:
        summary["by_" + variant_field] = {v: score(variant_successes[v], n) for v, n in variant_counts.items()}
    temp = summary_path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(summary_path)


if __name__ == "__main__":
    main()
