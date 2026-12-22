"""Replay the original eight inference groups on two GPUs and pair each answer by ID."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

SCRIPTS = Path(__file__).absolute().parent
RUN = SCRIPTS.parent
WORK = Path(os.environ.get("STARRUA_WORK_DIR", str(RUN))).expanduser()
CACHE_ROOT = Path(os.environ.get("STARRUA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "starrua"))).expanduser()
DATA = WORK / "data/retention_v1"
MODEL = RUN / "model"
OUT = RUN / "retention"
PROTOCOL = {
    "text": ("text_v2", "eval_worker.py", 32,
             "8a6e53d77b8da194b1c51c970039f42870ba1a38c4d8c78788a9f40aecc67145",
             "59a31578606f0c5f3411f35a2e950d5cdf8b1ac14c4bfa960463ff2778ae8603"),
    "visual": ("visual_v1", "eval_visual_worker.py", 16,
               "b21b238008efcfc3a94a25339bb7af99d71d9b36fdd0e7d1379ebc15ee1902ee",
               "bfb8661d6936316b01e25714789e1264f0342ea965b574fd52d1ae9b94a39b35"),
}
EXPECTED = {"gsm8k": (1319, 1244, 1272), "mmlu_pro": (12032, 8711, 9016), "realworldqa": (765, 548, 493)}
OLD_MODELS = {"base": WORK / "models/Qwen3.5-9B", "sft": WORK / "models/Qwen3.5-9B-PEAR-SFT-all-v1"}
ASSETS = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "processor_config.json"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def model_identity():
    weights = sorted(MODEL.glob("*.safetensors"))
    require(weights and all(p.stat().st_size for p in weights), f"Incomplete model: {MODEL}")
    proof = read_json(MODEL / "export_protocol.json")
    for key in ("original_sft_generation_defaults_equal", "original_sft_tokenizer_equal",
                "original_sft_processor_equal", "all_paired_prompt_tokens_equal"):
        require(proof.get(key) is True, f"Missing export protocol evidence: {key}")
    require(proof["step"] == 580 and proof["world_size"] == 2, "Unexpected checkpoint provenance")
    for kind, config in PROTOCOL.items():
        require(proof["data"][f"{kind}.jsonl"]["sha256"] == config[3], f"{kind}: export uses different input data")
    require(digest(MODEL / "generation_config.json") == proof["generation_config_sha256"],
            "Generation defaults changed after export")
    assets = {name: digest(MODEL / name) for name in ASSETS if (MODEL / name).is_file()}
    return {"path": str(MODEL), "weights": {p.name: digest(p) for p in weights},
            "assets": assets, "export_protocol_sha256": digest(MODEL / "export_protocol.json"),
            "model_config_sha256": digest(MODEL / "config.json")}


def grade_metadata(row):
    require(type(row["correct"]) is bool and row["correct"] == (row["prediction"] == row["gold"]),
            f"Invalid grade for {row['id']}")
    require(row["output_tokens"] == len(row["output_token_ids"]) and 0 < row["output_tokens"] <= 8192,
            f"Invalid response length for {row['id']}")
    return {key: row[key] for key in ("correct", "prediction", "extraction", "finish_reason")}


def match(row, expected, model, prompt=None):
    identity = expected["id"]
    for key in ("id", "dataset", "gold", "category", "image_sha256", "answer_kind"):
        require(row.get(key) == expected.get(key), f"{identity}: mismatched {key}")
    require(row["model"] == str(model), f"{identity}: wrong evaluated model {row['model']}")
    if prompt is not None:
        require((row["prompt_sha256"], row["prompt_tokens"]) == prompt, f"{identity}: prompt mismatch")
    if expected.get("image_sha256"):
        require((row["min_pixels"], row["max_pixels"]) == (65536, 1048576), f"{identity}: processor mismatch")


def load_reference(kind):
    suffix, worker, _, data_sha, worker_sha = PROTOCOL[kind]
    file = DATA / f"{kind}.jsonl"
    require(digest(file) == data_sha and digest(SCRIPTS / worker) == worker_sha, f"{kind}: protocol digest mismatch")
    with file.open() as stream:
        raw_rows = [json.loads(line) for line in stream]
    specs = []
    for raw in raw_rows:
        spec = {key: raw[key] for key in ("id", "dataset", "category", "answer_kind", "image_sha256") if key in raw}
        gold = raw["answer"]
        if spec["dataset"] == "gsm8k":
            gold = gold.replace(",", "").rstrip(".")
        elif kind == "visual":
            gold = gold.upper() if spec["answer_kind"] == "mcq" else gold.lower()
            require(digest(DATA / raw["image"]) == raw["image_sha256"], f"{spec['id']}: wrong image bytes")
        spec["gold"] = gold
        specs.append(spec)
    del raw_rows
    require(len(specs) == len({r["id"] for r in specs}), f"{kind}: duplicate data ID")
    refs = {}
    for name, model in OLD_MODELS.items():
        folder = WORK / "runs" / f"retention_{name}_{suffix}"
        cfg = read_json(folder / "config.json")
        for key, value in {"shards": 8, "limit": None, "seed": 12345, "temperature": 0,
                           "max_new_tokens": 8192, "max_model_len": 32768, "enable_thinking": True,
                           "dtype": "bfloat16", "data_sha256": data_sha, "model": str(model)}.items():
            require(cfg.get(key) == value, f"{folder}: bad {key}")
        if kind == "visual":
            require(cfg["batch_size"] == 16 and cfg["stop"] == "model_eos_only", "Visual sampling changed")
            for source, expected_sha in cfg["sources_sha256"].items():
                p = SCRIPTS / worker if Path(source).name == worker else Path(source)
                require(digest(p) == expected_sha, f"Changed visual source {p}")
        else:
            require(cfg["worker_sha256"] == worker_sha and cfg["stop_strings"] == [], "Text sampling changed")
            for filename, expected_sha in cfg["model_assets_sha256"].items():
                require(digest(model / filename) == expected_sha, f"Historical model asset drift: {model / filename}")
        answers = {}
        for shard in range(8):
            with (folder / f"shard_{shard}.jsonl").open("rb") as stream:
                for spec, line in zip(specs[shard::8], stream, strict=True):
                    row = json.loads(line)
                    match(row, spec, model, spec.get("prompt"))
                    spec["prompt"] = (row["prompt_sha256"], row["prompt_tokens"])
                    answers[row["id"]] = grade_metadata(row)
        totals = Counter(x["dataset"] for x in specs)
        for dataset, n in totals.items():
            expected = EXPECTED[dataset]
            hits = sum(answers[x["id"]]["correct"] for x in specs if x["dataset"] == dataset)
            require((n, hits) == (expected[0], expected[1 if name == "base" else 2]),
                    f"{name}/{dataset}: reference totals differ ({n}, {hits})")
        refs[name] = answers
    return specs, refs


def shard_rows(kind, shard, specs, repair=False):
    """Verify complete batches. On resume preserve a torn tail and replay its entire batch."""
    target = OUT / kind / f"shard_{shard}.jsonl"
    batch = PROTOCOL[kind][2]
    plan = specs[shard::8]
    rows, good_bytes = {}, 0
    if not target.exists():
        return rows
    with target.open("rb") as stream:
        for index, line in enumerate(stream):
            require(index < len(plan), f"{target}: excess output")
            if not line.endswith(b"\n"):
                require(repair, f"{target}: truncated last record")
                break
            row = json.loads(line)
            spec = plan[index]
            match(row, spec, MODEL, spec["prompt"])
            rows[spec["id"]] = grade_metadata(row)
            if len(rows) % batch == 0 or len(rows) == len(plan):
                good_bytes = stream.tell()
    if repair and target.stat().st_size != good_bytes:
        with target.open("r+b") as stream:
            stream.seek(good_bytes)
            tail = target.with_suffix(f".interrupted-{time.time_ns()}")
            tail.write_bytes(stream.read())
            stream.truncate(good_bytes)
        return shard_rows(kind, shard, specs)
    return rows


def terminate(children):
    active = [child for child in children if child.poll() is None]
    for child in active:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for child in active:
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run_wave(kind, shards, specs, lock):
    _, worker, _, _, _ = PROTOCOL[kind]
    folder = OUT / kind
    folder.mkdir(exist_ok=True)
    for attempt in range(1, 4):
        todo = [s for s in shards if len(shard_rows(kind, s, specs, repair=True)) != len(specs[s::8])]
        if not todo:
            return
        children = {}
        print(f"{kind} shards {todo} attempt {attempt}", flush=True)
        try:
            with ExitStack() as files:
                for shard in todo:
                    gpu = shard % 2
                    cache = CACHE_ROOT / f"retention_{'visual_' if kind == 'visual' else ''}gpu_{gpu}"
                    cache.mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                               CUDA_CACHE_PATH=str(cache / "cuda"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                               FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer_verl"),
                               FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=str(cache / "fa4_cute"))
                    cmd = [sys.executable, str(SCRIPTS / worker), "--model", str(MODEL), "--data", str(DATA / f"{kind}.jsonl"),
                           "--shards", "8", "--shard", str(shard), "--output", str(folder / f"shard_{shard}.jsonl")]
                    log = files.enter_context((folder / f"worker_{shard}.log").open("a"))
                    print(f"\nLaunch {time.strftime('%F %T %z')} GPU {gpu} shard {shard} attempt {attempt}", file=log, flush=True)
                    children[shard] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                                        start_new_session=True, pass_fds=(lock.fileno(),))
                deadline = time.monotonic() + 6 * 3600
                try:
                    for child in children.values():
                        child.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    print(f"{kind} exceeded the historical six-hour shard timeout", flush=True)
                print(f"{kind} subprocess exit codes {[p.poll() for p in children.values()]}", flush=True)
        finally:
            terminate(children.values())
        if all(len(shard_rows(kind, s, specs, repair=True)) == len(specs[s::8]) for s in shards):
            return
        if attempt < 3:
            time.sleep(10)
    raise RuntimeError(f"{kind} shards {shards} incomplete after 3 launches; see {folder}")


def compare(specs, refs, new):
    datasets = defaultdict(list)
    for r in specs:
        datasets[r["dataset"]].append(r["id"])
    result = {}
    for dataset, ids in datasets.items():
        ids.sort()
        correct = sum(new[i]["correct"] for i in ids)
        n = len(ids)
        item = {"n": n, "correct": correct, "accuracy": correct / n,
                "unparsed": sum(new[i]["prediction"] is None for i in ids),
                "length_limited": sum(new[i]["finish_reason"] == "length" for i in ids),
                "extraction": dict(Counter(new[i]["extraction"] for i in ids))}
        for name, ref in refs.items():
            gains = sum(new[i]["correct"] and not ref[i]["correct"] for i in ids)
            losses = sum(ref[i]["correct"] and not new[i]["correct"] for i in ids)
            # The paired accuracy change has just three possible per-example values: -1, 0, +1.
            rng = np.random.default_rng(20261129)
            boot = rng.multinomial(n, [losses/n, (n-losses-gains)/n, gains/n], size=10000)
            limits = np.quantile((boot[:, 2] - boot[:, 0]) * 100 / n, [0.025, 0.975])
            item[f"vs_{name}"] = {"reference_correct": correct + losses - gains,
                                 "reference_accuracy": (correct + losses - gains) / n,
                                 "change_pp": 100 * (gains-losses)/n, "paired_95pct_interval_pp": limits.tolist(),
                                 "wrong_to_correct": gains, "correct_to_wrong": losses}
        result[dataset] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-reference", action="store_true", help="CPU-only audit of original shards and replay scorer")
    args = parser.parse_args()
    if args.check_reference:
        for kind in PROTOCOL:
            specs, refs = load_reference(kind)
            check = compare(specs, refs, refs["sft"])
            require(all(x["vs_sft"]["paired_95pct_interval_pp"] == [0., 0.] for x in check.values()), "Self-check failed")
            print(json.dumps(check), flush=True)
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = {"model": model_identity(), "packages": {p: version(p) for p in ("torch", "vllm", "transformers")},
                    "protocol": {k: {"worker": p[1], "batch": p[2], "data_sha256": p[3], "worker_sha256": p[4]}
                                 for k, p in PROTOCOL.items()},
                    "cuda_visible_devices": [0, 1], "shards": 8, "shard_to_gpu": [i % 2 for i in range(8)]}
        manifest = OUT / "manifest.json"
        if manifest.exists():
            require(metadata == read_json(manifest), f"{manifest}: model or protocol changed since previous launch")
        else:
            require(not list(OUT.glob("*/shard_*.jsonl")), "Unidentified existing outputs, missing manifest")
            write_json(manifest, metadata)
        results = {}
        for kind in PROTOCOL:
            specs, refs = load_reference(kind)
            for first in range(0, 8, 2):
                run_wave(kind, [first, first + 1], specs, lock)
            rows = {}
            for s in range(8):
                part = shard_rows(kind, s, specs)
                require(len(part) == len(specs[s::8]), f"{kind}/{s}: incomplete")
                rows.update(part)
            results.update(compare(specs, refs, rows))
        report = {"model": str(MODEL), "manifest": str(manifest), "benchmarks": results,
                  "reference_runs": {n: {k: str(WORK / "runs" / f"retention_{n}_{p[0]}") for k, p in PROTOCOL.items()}
                                     for n in OLD_MODELS},
                  "paired_by": ["shard", "id", "dataset", "category", "gold", "prompt_sha256", "prompt_tokens",
                                "image_sha256 and answer_kind for visual examples"],
                  "bootstrap": {"replicates": 10000, "seed": 20261129, "unit": "example"}}
        write_json(RUN / "retention_comparison.json", report)
        print(json.dumps(results), flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
