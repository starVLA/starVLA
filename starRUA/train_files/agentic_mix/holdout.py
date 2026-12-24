"""Build a 9B StarRUA training mix holding out LIBERO-Long, LIBERO-90, Plus and Pro."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from types import SimpleNamespace

import prepare

HOLDOUT = re.compile(r"(?<![a-z0-9])libero[-_ ]?(?:10|90|long)(?![a-z0-9])", re.I)
BENCHMARK_HOLDOUTS = ("libero_plus", "libero_pro")
GSO = {"libero_goal", "libero_spatial", "libero_object"}
ARENA = {f"vla_arena_l{level}_{size}" for level in (0, 1) for size in "sml"}
LEGACY_REV = "580de025faf0731a59fcf0c5d73ff4969260fb3b"
SCALE_REV = "d51ee4d196d4c199bea4660fa6cc513ebe5b3eb2"
SCALE_SPLIT = "data/pear_100k_sft_positive.jsonl"
MAX_LENGTH = 164096
initialize_processor = prepare.initialize


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open("rb") as stream:
        for raw in stream:
            yield json.loads(raw), raw


def suite_of(row):
    return str(row.get("suite") or (row.get("env") or {}).get("suite") or "").lower()


def held_out(row):
    return any(HOLDOUT.search(str(value)) for value in (
        suite_of(row), row.get("base_suite"), row.get("source_suite"),
        row.get("original_suite"), row.get("task_demo_key"), row.get("episode_key"),
    ))


def excluded_benchmark(row):
    benchmark = str(row.get("benchmark", "")).lower().replace("-", "_")
    if benchmark in BENCHMARK_HOLDOUTS:
        return benchmark
    episode = str(row.get("task_demo_key") or row.get("episode_key") or "")
    namespace = episode.split("/", 1)[0].lower().replace("-", "_")
    return namespace if namespace in BENCHMARK_HOLDOUTS else None


def verify_index(path, expected):
    digest = prepare.file_sha(path)
    if digest != expected:
        raise ValueError(f"{path}: index digest differs from its receipt")
    return digest


def cache_rows(path, expected):
    verify_index(path, expected)
    for row, _ in read_rows(path):
        if row.get("padding_duplicate") or held_out(row) or excluded_benchmark(row):
            continue
        if not suite_of(row) or not 0 < row["loss_tokens"] <= row["tokens"] <= MAX_LENGTH:
            raise ValueError(f"{path}: invalid cache entry {row['uid']}")
        for key in ("row_path", "tokens_path", "packed_path"):
            if key in row:
                row[key] = str(path.parent / row[key])
        yield row


def image_name(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 3 or path.parts[0] != "media":
        raise ValueError(f"Unexpected image reference {value!r}")
    return str(path)


def conversation_id(record):
    # The extended release adds provenance fields to the old rows. Use the
    # actual dialogue and media references when matching the two snapshots.
    messages = json.dumps(record["messages"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return prepare.sha(messages.encode())


def source_inputs(work, scale):
    mix = Path(os.environ.get("STARRUA_MIX_ROOT", os.environ.get("PEAR_MIX_ROOT", work / "data/peaRSFT/agentic_mix_v1"))).absolute()
    mix_ready = read_json(mix / "READY.json")
    mix_audit = read_json(mix / "SUCCESS_AUDIT.json")
    if (mix_audit["train_sha256"] != mix_ready["sha256"]
            or mix_audit["failed_unique_trajectories"] or mix_audit["missing_success_evidence"]):
        raise ValueError("The local mixed index and success audit disagree")
    legacy_cache = work / "runs/peaRSFT_sharerua_8gpu_v1/data"
    old_ready = read_json(legacy_cache / "READY.json")
    datasets = Path(os.environ.get("STARRUA_DATASETS", os.environ.get("PEAR_DATASETS", work.parent / "datasets"))).absolute()
    legacy_root = datasets / "shareRUA/libero-pear-10k-trajectories"
    legacy = legacy_root / "snapshots" / LEGACY_REV
    old_split_name = "data/pear_sft_positive.jsonl"
    old_split = legacy / old_split_name
    old_receipt = read_json(legacy_root / "receipts" / LEGACY_REV / "verified.json")
    old_hash = verify_index(old_split, old_receipt["files"][old_split_name]["sha256"])

    release = read_json(scale.parent.parent / "receipts/manifest.json")
    if (release["sha"] != SCALE_REV or scale.name != SCALE_REV):
        raise ValueError("Unexpected 115K dataset revision")
    expected = next(row["lfs"]["sha256"] for row in release["siblings"] if row["rfilename"] == SCALE_SPLIT)
    new_hash = verify_index(scale / SCALE_SPLIT, expected)
    cached = list(cache_rows(mix / "train.jsonl", mix_ready["sha256"]))
    if len(cached) != mix_ready["unique_examples"]:
        raise ValueError("The eligible local cache differs from its frozen count")
    old_cached = list(cache_rows(legacy_cache / "train.jsonl", old_ready["index_sha256"]))
    if any(suite_of(row) not in GSO for row in old_cached):
        raise ValueError("Unexpected suite in filtered legacy ShareRUA cache")
    old_by_uid = {row["uid"]: row for row in old_cached}
    seen_dialogues = set()
    for record, _ in read_rows(old_split):
        if record["id"] in old_by_uid:
            if held_out(record) or record["success"] is not True or record["reward"] != 1:
                raise ValueError("The legacy cache and published success split disagree")
            seen_dialogues.add(conversation_id(record))
    if not 0 < len(seen_dialogues) <= len(old_cached):
        raise ValueError("Legacy cache has no matching source dialogues")
    return cached + old_cached, legacy, seen_dialogues, {
        "mixed_index": mix_ready["sha256"], "legacy_index": old_ready["index_sha256"],
        "legacy_positive": old_hash, "scale_positive": new_hash,
    }


def select_scale(scale, output, seen_dialogues):
    counts, retained, excluded = Counter(), Counter(), Counter()
    media = defaultdict(set)
    new = output / "sharerua115k"
    new.mkdir(exist_ok=True)
    rows_path = new / "rows.jsonl"
    temporary = rows_path.with_suffix(".tmp")
    known_ids = set()
    with temporary.open("w", encoding="utf-8") as stream:
        for row, raw in read_rows(scale / SCALE_SPLIT):
            suite, benchmark = suite_of(row), row["benchmark"]
            bucket = f"{benchmark}/{suite}"
            counts[bucket] += 1
            if row["success"] is not True or row["reward"] != 1:
                raise ValueError(f"Non-successful row in the release's positive split: {row['id']}")
            if excluded_benchmark(row):
                excluded[f"benchmark/{bucket}"] += 1
                continue
            if held_out(row):
                excluded[f"holdout/{bucket}"] += 1
                continue
            if suite not in GSO | ARENA or (suite in ARENA) != (benchmark == "vla_arena"):
                raise ValueError(f"Unknown benchmark/suite lineage in {row['id']}: {bucket}")
            uid = row["id"]
            if uid in known_ids:
                raise ValueError(f"Duplicate 115K source ID {uid}")
            known_ids.add(uid)
            fingerprint = conversation_id(row)
            if fingerprint in seen_dialogues:
                excluded[f"duplicate/{bucket}"] += 1
                continue
            seen_dialogues.add(fingerprint)
            turns, messages = row["turns"], row["messages"]
            if (len(turns) != row["num_turns"]
                    or [m["role"] for m in messages] != ["system"] + ["user", "assistant"] * len(turns)):
                raise ValueError(f"Unexpected role or turn count in {uid}")
            for turn, observation, answer in zip(turns, messages[1::2], messages[2::2], strict=True):
                images = [b for b in observation["content"] if b["type"] == "image"]
                if (len(images) != 2 or [b["image"] for b in images] != [im["path"] for im in turn["images"]]
                        or answer["content"] != turn["assistant_content"]):
                    raise ValueError(f"Mismatched camera or assistant payload in {uid}")
                for block in images:
                    name = image_name(block["image"])
                    group = PurePosixPath(name).parts[1]
                    # The object-layout perturbations share the libero_pert tar parts.
                    if group == "libero_objjit":
                        group = "libero_pert"
                    media[group].add(name)
                    block["image"] = str(output / name)
            native = {
                "uid": f"sharerua115k:{uid}", "episode_key": row["task_demo_key"], "suite": suite,
                "benchmark": benchmark, "source_sha256": prepare.sha(raw), "success": True,
                "success_evidence": f"ShareRUA {SCALE_REV}: success=true and reward=1",
                "messages": messages, "supervise": list(range(2, len(messages), 2)),
            }
            stream.write(prepare.json_line(native))
            retained[bucket] += 1
    expected = read_json(scale / "stats_100k_summary.json")["sft_positive_episodes"]
    if sum(counts.values()) != expected:
        raise ValueError("115K release positive row count differs from its summary")
    temporary.replace(rows_path)
    return media, dict(release_counts=counts, eligible=retained, excluded=excluded,
                       observation_files=sum(map(len, media.values())))


def index_archive_group(group, needed, archives, output, locations):
    for archive in archives:
        if not needed:
            break
        with tarfile.open(archive, "r:") as stream:
            for member in stream:
                name = member.name.removeprefix("./")
                stream.members.clear()
                if name not in needed:
                    continue
                if not member.isfile() or member.issparse() or member.size < 1:
                    raise ValueError(f"{archive}: invalid observation {name}")
                locations[str(output / name)] = (str(archive), member.offset_data, member.size)
                needed.remove(name)
                if not needed:
                    break
        print(f"{archive.name}: {len(needed)} {group} observations still needed", flush=True)
    if needed:
        raise ValueError(f"{group}: {len(needed)} missing observations, including {min(needed)}")


def archive_group(path):
    return re.sub(r"_part\d+$", "", path.stem.removeprefix("media_"))


def required_scale_archives(scale, media):
    release = read_json(scale.parent.parent / "receipts/manifest.json")
    return {
        row["rfilename"]: row["lfs"]["sha256"] for row in release["siblings"]
        if row["rfilename"].startswith("media_tars/") and archive_group(Path(row["rfilename"])) in media
    }


def index_media(media, legacy, scale, output, scale_archives):
    grouped = defaultdict(list)
    for archive in sorted((legacy / "media_tars").glob("*.tar")):
        grouped[archive_group(archive)].append(archive)
    for name, expected in sorted(scale_archives.items()):
        archive = scale / name
        verify_index(archive, expected)
        grouped[archive_group(archive)].append(archive)
    locations = {}
    for group, needed in media.items():
        index_archive_group(group, needed, grouped[group], output, locations)
    rows_path = output / "sharerua115k/rows.jsonl"
    temporary = rows_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row, _ in read_rows(rows_path):
            for message in row["messages"]:
                if isinstance(message["content"], list):
                    for block in message["content"]:
                        if block["type"] == "image":
                            block["image_archive"] = locations[block["image"]]
            stream.write(prepare.json_line(row))
    temporary.replace(rows_path)


def full_reasoning_template(template):
    boundary = "{%- if loop.index0 > ns.last_query_index %}"
    if template.count(boundary) != 1:
        raise ValueError("Unexpected reasoning branch in the 9B template")
    return template.replace(boundary, "{%- if true %}", 1)


def initialize_full_reasoning(model, rows):
    initialize_processor(model, rows)
    tokenizer = prepare.PROCESSOR.tokenizer
    tokenizer.chat_template = full_reasoning_template(tokenizer.chat_template)


def freeze(output, rows, batch, audited):
    unique = len(rows)
    if unique == 0 or batch < 1:
        raise ValueError("The training index and batch size must be nonempty")
    if (unique != len({row["uid"] for row in rows})
            or any(held_out(row) or excluded_benchmark(row) for row in rows)):
        raise ValueError("Duplicate UID, held-out suite or excluded benchmark in the merged index")
    rows.sort(key=lambda row: prepare.sha(row["uid"].encode()))
    padding = (-unique) % batch
    padded = rows + [dict(rows[i % unique], padding_duplicate=True) for i in range(padding)]
    temp = output / "train.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        for row in padded:
            stream.write(prepare.json_line(row))
    index = output / "train.jsonl"
    temp.replace(index)
    audit = output / "selection.json"
    prepare.write_json(output / "READY.json", {
        "train_index": str(index), "sha256": prepare.file_sha(index),
        "selection_sha256": prepare.file_sha(audit), "upstream": audited,
        "held_out_suites": ["libero_10", "libero_90"], "unique_examples": unique,
        "excluded_benchmarks": list(BENCHMARK_HOLDOUTS),
        "global_batch_size": batch, "rows": len(padded), "padding_duplicates": padding,
        "steps_per_epoch": len(padded) // batch, "max_length": max(row["tokens"] for row in rows),
        "tokens": sum(row["tokens"] for row in padded),
        "loss_tokens": sum(row["loss_tokens"] for row in padded),
        "suites": dict(Counter(suite_of(row) for row in rows)),
        "sources": dict(Counter(row.get("source_kind", "sharerua") for row in rows)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scale", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    work, scale, output = (p.resolve() for p in (args.work, args.scale, args.output))
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "READY.json").exists():
            raise FileExistsError(f"{output} is already frozen")
        cached, legacy, fingerprints, upstream = source_inputs(work, scale)
        media, selection = select_scale(scale, output, fingerprints)
        scale_archives = required_scale_archives(scale, media)
        selection["cached_examples"] = len(cached)
        selection["cached_by_suite"] = dict(Counter(suite_of(row) for row in cached))
        selection["excluded_benchmarks"] = list(BENCHMARK_HOLDOUTS)
        selection["required_scale_media"] = scale_archives
        selection["upstream"] = upstream
        prepare.write_json(output / "selection.json", selection)
        print(json.dumps(selection, indent=2), flush=True)
        if args.audit_only:
            return

        index_media(media, legacy, scale, output, scale_archives)
        model = work / "models/Qwen3.5-9B"
        prepare.initialize = initialize_full_reasoning
        prepare.prepare(SimpleNamespace(root=output, source="sharerua115k",
                                        model=model, workers=args.workers, max_length=MAX_LENGTH,
                                        recipe_files=(Path(__file__),)))
        new = output / "sharerua115k"
        audit = read_json(new / "token_audit.json")
        if audit["excluded"] or audit["accepted"] != sum(selection["eligible"].values()):
            raise ValueError("At least one eligible 115K dialogue did not fit the trainer")
        converted = list(cache_rows(new / "tokens.jsonl", audit["index_sha256"]))
        checks = prepare.verify_examples(output, model, ("sharerua115k",), full_reasoning_template)
        prepare.write_json(output / "adapter_checks.json", checks)
        freeze(output, cached + converted, args.batch, upstream)


if __name__ == "__main__":
    main()
