"""Add audited RoboCasa event samples to a frozen rollout holdout index."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path

import holdout
import prepare


SOURCE = "robocasa_completed876"


def load_robocasa(root, model):
    ready = holdout.read_json(root / "READY.json")
    for filename, key in (
        ("train.jsonl", "index_sha256"),
        ("source_manifest.json", "source_manifest_sha256"),
        ("export_admission.json", "export_admission_sha256"),
        ("token_audit.json", "token_audit_sha256"),
    ):
        holdout.verify_index(root / filename, ready[key])
    for filename, digest in ready["model_files_sha256"].items():
        holdout.verify_index(model / filename, digest)

    admission = holdout.read_json(root / "export_admission.json")
    audit = holdout.read_json(root / "token_audit.json")
    events = ready["robocasa_event_examples"]
    if (
        ready["offline_retrospective_teacher_admitted"] is not True
        or admission["robocasa_unseen_task_overlap"] != 0
        or audit["state"] != "PASS"
        or audit["all_native_rows_independently_decoded_loss_targets_match"] != events
    ):
        raise ValueError("The RoboCasa data does not match the audited offline SFT export")

    by_uid = {}
    for row, _ in holdout.read_rows(root / "train.jsonl"):
        if row.get("source_kind") != SOURCE or row.get("padding_duplicate"):
            continue
        if (
            holdout.suite_of(row) != "robocasa"
            or row["format"] != "native_agentic_v1"
            or not 0 < row["loss_tokens"] <= row["tokens"] <= holdout.MAX_LENGTH
        ):
            raise ValueError(f"Invalid RoboCasa event {row['uid']}")
        row["tokens_path"] = str(root / row["tokens_path"])
        original = by_uid.setdefault(row["uid"], row)
        if original != row:
            raise ValueError(f"Conflicting records for RoboCasa event {row['uid']}")

    rows = list(by_uid.values())
    manifest = holdout.read_json(root / "source_manifest.json")
    expected = {f"robocasa/{item['episode_id']}" for item in manifest["completed_cases"]}
    episodes = {row["episode_key"] for row in rows}
    if len(rows) != events or episodes != expected or len(episodes) != ready["robocasa_complete_trajectories"]:
        raise ValueError("The selected RoboCasa events do not cover the audited episodes")
    return rows, {
        "index_sha256": ready["index_sha256"],
        "export_admission_sha256": ready["export_admission_sha256"],
        "token_audit_sha256": ready["token_audit_sha256"],
        "source_manifest_sha256": ready["source_manifest_sha256"],
        "episodes": len(episodes),
        "examples": events,
        "protocols": dict(Counter(row["protocol_id"] for row in rows)),
        "tokens": sum(row["tokens"] for row in rows),
        "loss_tokens": sum(row["loss_tokens"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--robocasa", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base, robocasa, model, output = (p.resolve() for p in (args.base, args.robocasa, args.model, args.output))
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "READY.json").exists():
            raise FileExistsError(f"{output} is already frozen")
        ready = holdout.read_json(base / "READY.json")
        if ready["held_out_suites"] != ["libero_10", "libero_90"] or ready["excluded_benchmarks"] != list(
            holdout.BENCHMARK_HOLDOUTS
        ):
            raise ValueError("The base has a different LIBERO holdout policy")
        holdout.verify_index(base / "selection.json", ready["selection_sha256"])
        base_rows = list(holdout.cache_rows(base / "train.jsonl", ready["sha256"]))
        if len(base_rows) != ready["unique_examples"]:
            raise ValueError("The original mix does not match its frozen row count")
        new_rows, admission = load_robocasa(robocasa, model)
        upstream = {
            "base_index_sha256": ready["sha256"],
            "base_selection_sha256": ready["selection_sha256"],
            "robocasa_offline_demonstrations": admission,
        }
        prepare.write_json(output / "selection.json", upstream)
        holdout.freeze(output, base_rows + new_rows, ready["global_batch_size"], upstream)
        print((output / "READY.json").read_text(), end="")


if __name__ == "__main__":
    main()
