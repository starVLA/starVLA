"""Build native multi-turn Qwen caches, then freeze a one-pass StarRUA training index."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch


SOURCES = ("guava", "captain", "embodiedbench", "yam")
BASE_SUITES = {"libero_goal", "libero_spatial", "libero_object"}
MESSAGE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n", re.S)
MODEL_FILES = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja")
PROCESSOR = None
ROW_FILE = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def json_line(row):
    return json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"


def initialize(model, rows):
    global PROCESSOR, ROW_FILE
    from transformers import AutoProcessor

    torch.set_num_threads(1)
    PROCESSOR = AutoProcessor.from_pretrained(model, local_files_only=True)
    ROW_FILE = Path(rows).open("rb")


@lru_cache(maxsize=2048)
def observation(path, archive=None):
    if archive is None:
        data = Path(path).read_bytes()
    else:
        from starVLA.dataloader.agentic_dataset.cached_rollout import read_observation_bytes

        data = read_observation_bytes(path, archive)
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        image.verify()
    processor = PROCESSOR.image_processor
    patches = processor.get_number_of_image_patches(height, width)
    return sha(data), patches // processor.merge_size**2


def render_tokens(row):
    messages = row["messages"]
    targets = set(row["supervise"])
    assistant = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not targets or not targets.issubset(assistant) or len(targets) != len(row["supervise"]):
        raise ValueError("supervise must identify distinct assistant messages")
    observations = []
    widths = []
    expected_roles = []
    if row.get("tools") and messages[0]["role"] != "system":
        expected_roles.append("system")
    previous = None
    for m in messages:
        role = m["role"]
        if role != "tool" or previous != "tool":
            expected_roles.append("user" if role == "tool" else role)
        previous = role
        if isinstance(m.get("content"), list):
            for block in m["content"]:
                if block["type"] == "image":
                    if role not in {"user", "tool"}:
                        raise ValueError("image outside an observation message")
                    path = block["image"]
                    if not Path(path).is_absolute():
                        raise ValueError("source observation must have a resolved path")
                    archive = tuple(block.get("image_archive", ()))
                    digest, width = observation(path, archive or None)
                    observation_item = (path, digest, archive) if archive else (path, digest)
                    observations.append(observation_item)
                    widths.append(width)
    tok = PROCESSOR.tokenizer
    text = tok.apply_chat_template(messages, tools=row.get("tools") or None,
                                   tokenize=False, add_generation_prompt=False)
    spans = list(MESSAGE.finditer(text))
    if ([m[1] for m in spans] != expected_roles
            or "".join(m[0] for m in spans) != text
            or text.count("<|im_end|>") != len(spans)
            or text.count("<|im_start|>") != len(spans)):
        raise ValueError("ambiguous role boundaries in rendered chat")
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = np.asarray(encoded.input_ids, dtype=np.int32)
    offsets = np.asarray(encoded.offset_mapping)
    mask = np.zeros(len(ids), dtype=np.uint8)
    for index, m in zip(assistant, (m for m in spans if m[1] == "assistant"), strict=True):
        if index not in targets:
            continue
        body = m[2]
        begin, end = m.span(2)
        empty_think = "<think>\n\n</think>\n\n"
        if body.startswith(empty_think):
            begin += len(empty_think)
        if begin >= end:
            raise ValueError("empty supervised assistant reply")
        # Include the message terminator. Leave role prefixes, synthetic empty
        # reasoning, newlines between messages and every observation unlabelled.
        left = offsets[:, 0].searchsorted(begin)
        right = offsets[:, 1].searchsorted(end + len("<|im_end|>"), side="right")
        if right <= left or ids[right - 1] != tok.convert_tokens_to_ids("<|im_end|>"):
            raise ValueError("assistant terminator tokenization mismatch")
        mask[left:right] = 1
    image_positions = np.flatnonzero(ids == tok.convert_tokens_to_ids("<|image_pad|>"))
    if len(image_positions) != len(widths) or mask[image_positions].any():
        raise ValueError("rendered image placeholders and visible observation list disagree")
    repeats = np.ones(len(ids), dtype=np.int32)
    repeats[image_positions] = widths
    return torch.from_numpy(np.repeat(ids, repeats)), torch.from_numpy(np.repeat(mask, repeats)), observations


def convert(job):
    offset, directory, signature, source, limit = job
    ROW_FILE.seek(offset)
    raw = ROW_FILE.readline()
    row = json.loads(raw)
    uid = row["uid"]
    if (row["success"] is not True or not row["success_evidence"] or not row["episode_key"]
            or not re.fullmatch("[0-9a-f]{64}", row["source_sha256"])):
        raise ValueError(f"{uid}: missing success or source evidence")
    suite = row["suite"].lower()
    if "long" in suite or suite in {"libero_10", "libero-10"} or (source == "captain" and suite not in BASE_SUITES):
        raise ValueError(f"{uid}: ineligible suite {suite}")
    row_sha = sha(raw)
    path = directory / (sha((signature + row_sha).encode()) + ".pt")
    try:
        if path.exists():
            cache = torch.load(path, map_location="cpu", weights_only=True)
            if (cache["uid"], cache["row_sha256"], cache["source_sha256"]) != (uid, row_sha, row["source_sha256"]):
                raise ValueError("cache fingerprint mismatch")
            ids, mask, images = cache["input_ids"], cache["loss_mask"], cache["observations"]
        else:
            ids, mask, images = render_tokens(row)
            if images and len(ids) <= limit:
                temp = path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(dict(uid=uid, row_sha256=row_sha, source_sha256=row["source_sha256"],
                                input_ids=ids, loss_mask=mask, observations=images), temp)
                temp.replace(path)
    except Exception as exc:
        raise RuntimeError(f"{source} at byte {offset}, uid={uid}: {exc}") from exc
    item = dict(uid=uid, episode_key=row["episode_key"], suite=suite, source_kind=source,
                tokens=len(ids), loss_tokens=int(mask.sum()), turns=len(row["supervise"]),
                images=len(images), row_sha256=row_sha, source_sha256=row["source_sha256"],
                row_offset=offset)
    if not images or len(ids) > limit:
        item["excluded"] = "no_visible_image" if not images else "over_context_limit"
    else:
        item.update(format="native_agentic_v1", tokens_path=str(path))
    return item


def prepare(args):
    directory = args.root.absolute() / args.source
    rows = directory / "rows.jsonl"
    cache = directory / "tokens"
    cache.mkdir(exist_ok=True)
    files = [Path(__file__), *(args.model / n for n in MODEL_FILES), *getattr(args, "recipe_files", ())]
    signature = sha("".join(file_sha(p) for p in files).encode())
    offsets = []
    with rows.open("rb") as stream:
        while True:
            start = stream.tell()
            if not stream.readline():
                break
            offsets.append(start)
    if not offsets:
        raise ValueError(f"no source records in {rows}")
    jobs = ((offset, cache, signature, args.source, args.max_length) for offset in offsets)
    index = directory / "tokens.jsonl.tmp"
    exclusions = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.model, rows)) as pool, index.open("w") as out:
        for i, result in enumerate(pool.map(convert, jobs, chunksize=8), 1):
            if "excluded" in result:
                exclusions.append(result)
            else:
                out.write(json_line(result))
            if i % 250 == 0 or i == len(offsets):
                print(f"{args.source}: {i}/{len(offsets)} processed, {len(exclusions)} excluded", flush=True)
    index.replace(directory / "tokens.jsonl")
    write_json(directory / "token_audit.json", dict(input_rows=len(offsets), accepted=len(offsets)-len(exclusions),
               excluded=exclusions, rows_sha256=file_sha(rows), index_sha256=file_sha(directory / "tokens.jsonl"),
               preprocessor_sha256=signature))


def verify_examples(root, model, sources=SOURCES, chat_template=None):
    from transformers import AutoProcessor
    from starVLA.dataloader.agentic_dataset.cached_rollout import VerlRolloutDataset, read_observation_bytes
    from types import SimpleNamespace

    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    if chat_template is not None:
        proc.tokenizer.chat_template = chat_template(proc.tokenizer.chat_template)
    checks = {}
    for source in sources:
        d = root / source
        dataset = VerlRolloutDataset(str(d / "tokens.jsonl"), proc.tokenizer,
                                     SimpleNamespace(max_length=164096), proc)
        entries = dataset.dataset.datasets[0].entries
        # Check both an ordinary and a longest conversation through the training
        # adapter and independently through the checkpoint's multimodal processor.
        checks[source] = []
        for i in sorted({0, max(range(len(entries)), key=lambda j: entries[j]["tokens"])}):
            e = entries[i]
            with (d / "rows.jsonl").open("rb") as stream:
                stream.seek(e["row_offset"])
                raw = stream.readline()
            if sha(raw) != e["row_sha256"]:
                raise ValueError("example pointer no longer matches")
            row = json.loads(raw)
            actual = dataset[i]
            images = []
            for m in row["messages"]:
                if isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if b["type"] == "image":
                            data = read_observation_bytes(b["image"], b.get("image_archive"))
                            with Image.open(io.BytesIO(data)) as im:
                                images.append(im.convert("RGB"))
            chat = proc.tokenizer.apply_chat_template(row["messages"], tools=row.get("tools") or None,
                                                      tokenize=False, add_generation_prompt=False)
            ref = proc(images=images, text=[chat], return_tensors="pt", add_special_tokens=False)
            mm = actual["multi_modal_inputs"]
            if (not torch.equal(actual["input_ids"], ref.input_ids[0])
                    or not torch.equal(mm["image_grid_thw"], ref.image_grid_thw)
                    or not torch.equal(mm["pixel_values"], ref.pixel_values.to(torch.bfloat16))
                    or actual["position_ids"].shape != (4, e["tokens"])
                    or int(actual["loss_mask"].sum()) != e["loss_tokens"]):
                raise ValueError(f"{source}/{e['uid']}: reference processor comparison failed")
            checks[source].append({k: e[k] for k in ("uid", "tokens", "loss_tokens", "turns", "images")})
            del actual, ref, mm, images
    return checks


def combined_stats(rows):
    return dict(examples=len(rows), tokens=sum(r["tokens"] for r in rows),
                loss_tokens=sum(r["loss_tokens"] for r in rows))


def freeze(args):
    if args.batch < 1:
        raise ValueError("The global batch size must be positive")
    root, base = args.root.absolute(), args.base.absolute()
    if (root / "READY.json").exists():
        raise FileExistsError("mix already frozen; use a new output directory for a new experiment")
    base_index = base / "train.jsonl"
    base_hash = file_sha(base_index)
    audit = json.loads((base / "SUCCESS_AUDIT.json").read_text())
    if (base_hash != args.base_sha256 or audit["train_sha256"] != base_hash
            or audit["failed_unique_trajectories"] or audit["missing_success_evidence"]):
        raise ValueError("base index and success audit disagree")
    rows = []
    seen = set()
    for line in base_index.open():
        row = json.loads(line)
        if row["env"]["suite"] not in BASE_SUITES:
            raise ValueError(f"base contains non-GSO episode: {row['uid']}")
        if row.get("padding_duplicate") and row["uid"] in seen:
            continue
        if row["uid"] in seen:
            raise ValueError(f"unexpected duplicate base UID {row['uid']}")
        for key in ("tokens_path", "row_path", "packed_path"):
            if key in row:
                row[key] = str(base / row[key])
        seen.add(row["uid"])
        rows.append(row)
    if len(rows) != audit["successful_unique_trajectories"]:
        raise ValueError("base success count mismatch")
    sources = {"local_pear": dict(**combined_stats(rows), episodes=len(rows),
                                  by_kind=dict(Counter(r["source_kind"] for r in rows)))}
    proofs = {"local_pear": dict(index_sha256=base_hash, audit_sha256=file_sha(base / "SUCCESS_AUDIT.json"))}
    for source in SOURCES:
        d = root / source
        token_audit = json.loads((d / "token_audit.json").read_text())
        source_audit = json.loads((d / "audit.json").read_text())
        if (source_audit["rows_sha256"] != token_audit["rows_sha256"]
                or token_audit["index_sha256"] != file_sha(d / "tokens.jsonl")
                or token_audit["rows_sha256"] != file_sha(d / "rows.jsonl")):
            raise ValueError(f"{source}: source or token index changed after preparation")
        items = list(map(json.loads, (d / "tokens.jsonl").open()))
        if len(items) != token_audit["accepted"] or not items:
            raise ValueError(f"{source}: invalid token index count")
        for r in items:
            if r["uid"] in seen or r["source_kind"] != source or not 0 < r["loss_tokens"] <= r["tokens"] <= 164096:
                raise ValueError(f"{source}: invalid/duplicate training example {r['uid']}")
            seen.add(r["uid"])
        sources[source] = dict(**combined_stats(items), episodes=len({r["episode_key"] for r in items}),
                               targeted_turns=sum(r["turns"] for r in items), images=sum(r["images"] for r in items),
                               by_suite=dict(Counter(r["suite"] for r in items)))
        rows.extend(items)
        proofs[source] = {n: file_sha(d / n) for n in ("audit.json", "token_audit.json", "rows.jsonl", "tokens.jsonl")}
    checks = verify_examples(root, args.model)
    unique = len(rows)
    stats = combined_stats(rows)
    # Use a reproducible order independent of which source writer finished first.
    rows.sort(key=lambda r: sha(r["uid"].encode()))
    extra = (-unique) % args.batch
    rows += [dict(rows[i % unique], padding_duplicate=True) for i in range(extra)]
    index = root / "train.jsonl"
    temp = index.with_suffix(".tmp")
    with temp.open("w") as stream:
        for r in rows:
            stream.write(json_line(r))
    temp.replace(index)
    digest = file_sha(index)
    write_json(root / "SUCCESS_AUDIT.json", dict(train_sha256=digest, unique_examples=unique,
               successful_unique_trajectories=unique, failed_unique_trajectories=0, missing_success_evidence=0,
               upstream=proofs, multimodal_reference_checks=checks))
    manifest = dict(train_index=str(index), sha256=digest, unique_examples=unique, unique_trajectories=unique,
                    unique_episodes=sum(s["episodes"] for s in sources.values()), rows=len(rows),
                    padding_duplicates=extra, global_batch_size=args.batch, steps_per_epoch=len(rows)//args.batch,
                    tokens=stats["tokens"], loss_tokens=stats["loss_tokens"],
                    tokens_with_padding=sum(r["tokens"] for r in rows),
                    loss_tokens_with_padding=sum(r["loss_tokens"] for r in rows),
                    max_length=max(r["tokens"] for r in rows), long_episodes=0, held_out_suite="libero_10",
                    success_audit_sha256=file_sha(root / "SUCCESS_AUDIT.json"), sources=sources)
    write_json(root / "READY.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "freeze"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=164096)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--base-sha256")
    args = parser.parse_args()
    if args.command == "prepare" and args.source:
        prepare(args)
    elif args.command == "freeze" and args.base and args.base_sha256:
        freeze(args)
    else:
        parser.error("prepare needs --source; freeze needs --base and --base-sha256")
