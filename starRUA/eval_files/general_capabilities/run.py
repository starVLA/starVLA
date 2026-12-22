"""Eight original inference shards per modality, with a shared two-node completion receipt."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import historical as ref
import eval_worker
import eval_visual_worker

CODE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("RUN_DIR", CODE.parents[1])).resolve()
WORK = ref.WORK
STEP = 965
TRAIN_SHA = "c53b437b11d591faa278ab903c48cd0eddcd822568f7142a422b5dee296d368a"
PROTOCOL_SHA = {
    "historical.py": "1a782af71c8fc8c430f463cf971a4a9b400e8e5ffa62943cea6f812bad02293d",
    **{v[1]: v[4] for v in ref.PROTOCOL.values()},
}
read = ref.read_json
sha = ref.digest
check = ref.require


def write(path, obj):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix="." + path.name + ".", delete=False
    ) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        temp = Path(f.name)
    temp.replace(path)


def sources():
    for filename, expected in PROTOCOL_SHA.items():
        check(
            sha(CODE / filename) == expected,
            f"Changed historical evaluation source: {filename}",
        )


def verify_identity(run):
    bind = read(run / "launch-binding.json")
    ckpt = run / "ckpt" / f"global_step_{STEP}"
    model = run / "model"
    check(
        bind["optimizer_steps"] == STEP
        and bind["index_sha256"] == TRAIN_SHA
        and bind.get("variant") == "agentic_mix_v1",
        "Expected 965-step mixed training binding and frozen index",
    )
    check(
        sha(Path(bind["index"])) == TRAIN_SHA
        and int((run / "ckpt/latest_checkpointed_iteration.txt").read_text()) == STEP,
        "Training input or checkpoint marker changed",
    )
    launch = bind["launch_files"]
    addons = {str((CODE / n).relative_to(run)) for n in ("run.py", *PROTOCOL_SHA)}
    check(
        addons.issubset(launch), "Retention sources were not included in launch binding"
    )
    for file, expected in launch.items():
        check(sha(run / file) == expected, "Bound launch source differs: " + file)
    for file, expected in bind["source_files"].items():
        check(
            sha(run / "source" / file) == expected,
            "Bound starVLA source differs: " + file,
        )
    train = read(run / "training_verified.json")
    check(
        train["steps"] == STEP
        and train["index_sha256"] == TRAIN_SHA
        and train["global_batch"] == 64
        and all(
            train[k] is True
            for k in (
                "all_global_token_counts_match",
                "all_metrics_finite",
                "all_step_lrs_match_cosine",
            )
        )
        and train["checkpoint"]["path"] == str(ckpt)
        and train["checkpoint"]["fsdp_config"]["world_size"] == 16,
        "Final training audit differs",
    )
    export = model / "long_export.json"
    info = read(export)
    ident = info["checkpoint"]
    check(
        ident["step"] == STEP
        and ident["world_size"] == 16
        and ident["shard_group_size"] == 8
        and ident["source"] == str(ckpt),
        "Export bound to a different checkpoint",
    )
    expected_shards = {f"model_world_size_16_rank_{i}.pt" for i in range(8)}
    check(
        set(ident["shards_bytes_mtime_ns"]) == expected_shards,
        "Unexpected export source shards",
    )
    for n, expected in ident["shards_bytes_mtime_ns"].items():
        stat = (ckpt / n).stat()
        check(
            [stat.st_size, stat.st_mtime_ns] == expected
            and stat.st_size == train["checkpoint"]["shard_bytes"][n],
            n,
        )
    hashes = info["files_sha256"]
    check(
        set(hashes) == {p.name for p in model.iterdir() if p.is_file() and p != export}
        and any(n.endswith(".safetensors") for n in hashes),
        "Export inventory differs",
    )
    for name, expected in hashes.items():
        check(sha(model / name) == expected, "Exported asset digest differs: " + name)
    b = {"model": str(model), "eval_step": STEP, "export_sha256": sha(export)}
    long = read(run / "long_results.json")
    check(
        long["model_binding"] == b
        and long["long500"]["episodes"] == 500
        and {(r["task"], r["trial"]) for r in long["trials"]}
        == {(t, i) for t in range(10) for i in range(50)}
        and len(long["trials"]) == 500,
        "LONG500 belongs to a different or partial run",
    )
    for p in ("publication.json", "publication-ack.json", "node-0.json", "node-1.json"):
        check(read(run / "long" / p) == b, "Missing matching LONG receipt: " + p)
    return dict(
        model_binding=b,
        train_index_sha256=TRAIN_SHA,
        launch_binding_sha256=sha(run / "launch-binding.json"),
        training_verified_sha256=sha(run / "training_verified.json"),
        long_results_sha256=sha(run / "long_results.json"),
        long_publication_sha256=sha(run / "long/publication.json"),
        long_ack_sha256=sha(run / "long/publication-ack.json"),
    )


def jobs(rank, nodes):
    if nodes == 1:
        return [[(kind, s, s) for s in range(8)] for kind in ("text", "visual")]
    return [
        [
            (kind, 4 * rank + i, (4 if kind == "visual" else 0) + i)
            for kind in ("text", "visual")
            for i in range(4)
        ]
    ]


class Rendezvous:
    def __init__(self, out, rank, nodes, poll=3):
        self.out = out
        self.rank = rank
        self.nodes = nodes
        self.poll = poll
        self.token = uuid.uuid4().hex
        self.peer_token = None
        self.started = time.time()
        self.state = "starting"
        self.update("starting")

    def path(self, rank):
        return self.out / f"node-{rank}-attempt.json"

    def update(self, state, **extra):
        self.state = state
        write(
            self.path(self.rank),
            dict(
                token=self.token,
                peer=self.peer_token,
                state=state,
                started=self.started,
                updated=time.time(),
                **extra,
            ),
        )

    def peer(self):
        if self.nodes == 1 or not self.path(1 - self.rank).exists():
            return {}
        return read(self.path(1 - self.rank))

    def check_peer(self):
        p = self.peer()
        if not p:
            return
        if p["state"] == "failed" and (
            p.get("peer") == self.token or p["updated"] >= self.started
        ):
            raise RuntimeError(
                "Retention peer failed: " + p.get("error", "unspecified")
            )
        if (
            self.peer_token
            and p["token"] != self.peer_token
            and p.get("started", 0) > self.started
        ):
            raise RuntimeError("Retention peer was replaced during this attempt")

    def join(self, seconds=1800):
        if self.nodes == 1:
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            p = self.peer()
            if p:
                if p["state"] == "failed" and (
                    p.get("peer") == self.token or p["updated"] >= self.started
                ):
                    raise RuntimeError(
                        "Retention peer failed during rendezvous: "
                        + p.get("error", "unspecified")
                    )
                if (
                    p["state"] in ("starting", "running")
                    and p["token"] != self.peer_token
                ):
                    self.peer_token = p["token"]
                    self.update("starting")
                if (
                    self.peer_token
                    and p.get("peer") == self.token
                    and p["token"] == self.peer_token
                ):
                    return
            time.sleep(self.poll)
        raise TimeoutError("No live peer acknowledged this retention launch")

    def attempt_tokens(self):
        if self.nodes == 1:
            return [self.token]
        check(self.peer_token, "Missing live peer token")
        return (
            [self.token, self.peer_token]
            if self.rank == 0
            else [self.peer_token, self.token]
        )

    def wait(self, condition, seconds=24 * 3600):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.check_peer()
            if condition():
                return
            time.sleep(self.poll)
        raise TimeoutError("Timed out waiting for retention peer/publication")


def ensure_manifest(out, binding):
    with (out / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = out / "manifest.json"
        if dest.exists():
            check(
                read(dest) == binding, "Retention identity or protocol drift on resume"
            )
        else:
            check(
                not list(out.glob("*/shard_*.jsonl")),
                "Refusing unbound previous outputs",
            )
            write(dest, binding)
    return sha(out / "manifest.json")


def dispatch(wave, plan, coord, lock, gpus):
    for attempt in range(1, 4):
        coord.check_peer()
        missing = [
            (kind, s, g)
            for kind, s, g in wave
            if len(ref.shard_rows(kind, s, plan[kind][0], repair=True))
            != len(plan[kind][0][s::8])
        ]
        if not missing:
            return
        children = []
        try:
            with ExitStack() as files:
                for kind, s, g in missing:
                    out = coord.out / kind
                    out.mkdir(exist_ok=True)
                    gpu = gpus[g]
                    cache = (
                        Path(os.environ.get("STARRUA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "starrua"))).expanduser()
                        / f"retention_{'visual_' if kind == 'visual' else ''}gpu_{gpu}"
                    )
                    cache.mkdir(parents=True, exist_ok=True)
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        CUDA_CACHE_PATH=str(cache / "cuda"),
                        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                        FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer_verl"),
                        FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=str(cache / "fa4_cute"),
                    )
                    for var in (
                        "RANK",
                        "LOCAL_RANK",
                        "GROUP_RANK",
                        "WORLD_SIZE",
                        "LOCAL_WORLD_SIZE",
                        "NODE_RANK",
                        "MASTER_ADDR",
                        "MASTER_PORT",
                        "RAY_ADDRESS",
                        "TORCHELASTIC_RUN_ID",
                    ):
                        env.pop(var, None)
                    argv = [
                        sys.executable,
                        "-B",
                        str(CODE / ref.PROTOCOL[kind][1]),
                        "--model",
                        str(ref.MODEL),
                        "--data",
                        str(ref.DATA / f"{kind}.jsonl"),
                        "--shards",
                        "8",
                        "--shard",
                        str(s),
                        "--output",
                        str(out / f"shard_{s}.jsonl"),
                    ]
                    log = files.enter_context((out / f"worker_{s}.log").open("a"))
                    print(
                        time.strftime("%F %T %z"),
                        f"node {coord.rank} gpu {gpu} {kind} shard {s} attempt {attempt}",
                        file=log,
                        flush=True,
                    )
                    children.append(
                        subprocess.Popen(
                            argv,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=env,
                            start_new_session=True,
                            pass_fds=(lock.fileno(),),
                        )
                    )
                deadline = time.monotonic() + 6 * 3600
                while (
                    any(p.poll() is None for p in children)
                    and time.monotonic() < deadline
                ):
                    coord.check_peer()
                    time.sleep(4)
        finally:
            ref.terminate(children)
        print(
            "retention child exits",
            [(k, s, c.returncode) for (k, s, _), c in zip(missing, children)],
            flush=True,
        )
    for k, s, _ in wave:
        check(
            len(ref.shard_rows(k, s, plan[k][0], repair=True)) == len(plan[k][0][s::8]),
            f"{k}/{s} incomplete after retries",
        )


def extraction_check(kind, file):
    mcq = (
        eval_visual_worker.load_mcq_extractor(
            str(ref.DATA / "reference/realworldqa_mcq_extract.py")
        )
        if kind == "visual"
        else None
    )
    n = 0
    with file.open() as f:
        for line in f:
            r = json.loads(line)
            ans, reason = (
                eval_worker.extract(r, r["text"])
                if kind == "text"
                else eval_visual_worker.extract(r, r["text"], mcq)
            )
            check(
                (ans, reason, ans == r["gold"])
                == (r["prediction"], r["extraction"], r["correct"]),
                "Re-extraction drift: " + r["id"],
            )
            n += 1
    return n


def completions(out, signature, tokens):
    for rank in range(len(tokens)):
        path = out / f"node-{rank}-complete.json"
        if not path.is_file():
            return False
        rec = read(path)
        if (
            rec.get("manifest_sha256") != signature
            or rec.get("attempt_tokens") != tokens
            or rec.get("rank") != rank
        ):
            return False
    return True


def publish(coord, make_report, signature, results):
    out = coord.out
    pub = out / "publication.json"
    ack = out / "publication-ack.json"
    tokens = coord.attempt_tokens()
    if coord.rank == 0:
        coord.wait(lambda: completions(out, signature, tokens))
        report = make_report()
        write(results, report)
        proof = {
            "manifest_sha256": signature,
            "attempt_tokens": tokens,
            "report_sha256": sha(results),
            "report": str(results),
            "node_completion_sha256": [
                sha(out / f"node-{r}-complete.json") for r in range(coord.nodes)
            ],
        }
        write(pub, proof)
        if coord.nodes == 1:
            write(ack, proof)
        coord.wait(lambda: ack.is_file() and read(ack) == proof)
    else:

        def valid():
            if (
                not pub.is_file()
                or not results.is_file()
                or not completions(out, signature, tokens)
            ):
                return False
            a = read(pub)
            return (
                a.get("attempt_tokens") == tokens
                and a["manifest_sha256"] == signature
                and a["report_sha256"] == sha(results)
                and a["node_completion_sha256"]
                == [sha(out / f"node-{r}-complete.json") for r in range(coord.nodes)]
            )

        coord.wait(valid)
        write(ack, read(pub))


def run(rank, nodes):
    out = RUN / "retention"
    out.mkdir(exist_ok=True)
    ref.OUT = out
    ref.MODEL = RUN / "model"
    with (out / f".rank-{rank}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = Rendezvous(out, rank, nodes)
        try:
            c.join()
            c.update("running")
            sources()
            identity = verify_identity(RUN)
            manifest = dict(
                identity=identity,
                nodes=nodes,
                shards_per_modality=8,
                placement=[jobs(i, nodes) for i in range(nodes)],
                seed=12345,
                temperature=0,
                max_model_len=32768,
                max_new_tokens=8192,
                enable_thinking=True,
                eos_only=True,
                packages={p: version(p) for p in ("torch", "vllm", "transformers")},
                protocol={
                    k: {
                        "worker": v[1],
                        "batch": v[2],
                        "data_sha256": v[3],
                        "worker_sha256": v[4],
                    }
                    for k, v in ref.PROTOCOL.items()
                },
            )
            signature = ensure_manifest(out, json.loads(json.dumps(manifest)))
            plan = {k: ref.load_reference(k) for k in ref.PROTOCOL}
            import torch

            gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if gpus == [""]:
                gpus = list(map(str, range(8)))
            check(
                len(gpus) == len(set(gpus)) == torch.cuda.device_count() == 8,
                "Expected eight distinct assigned GPUs",
            )
            for wave in jobs(rank, nodes):
                dispatch(wave, plan, c, lock, gpus)
            proof = {}
            for wave in jobs(rank, nodes):
                for kind, s, _ in wave:
                    p = out / kind / f"shard_{s}.jsonl"
                    n = extraction_check(kind, p)
                    check(n == len(plan[kind][0][s::8]), "Incomplete rescoring")
                    proof[str(p.relative_to(out))] = dict(count=n, sha256=sha(p))
            write(
                out / f"node-{rank}-complete.json",
                dict(
                    manifest_sha256=signature,
                    rank=rank,
                    attempt_tokens=c.attempt_tokens(),
                    shards=proof,
                ),
            )

            def report():
                files = {}
                for i in range(nodes):
                    node = read(out / f"node-{i}-complete.json")
                    check(
                        node["rank"] == i
                        and node["attempt_tokens"] == c.attempt_tokens()
                        and node["manifest_sha256"] == signature
                        and not (files.keys() & node["shards"].keys()),
                        "Overlapping shard receipts",
                    )
                    files.update(node["shards"])
                hits = {}
                for kind, (specs, refs) in plan.items():
                    all_rows = {}
                    for s in range(8):
                        name = f"{kind}/shard_{s}.jsonl"
                        check(
                            files[name]
                            == dict(count=len(specs[s::8]), sha256=sha(out / name)),
                            "Published shard changed",
                        )
                        subset = ref.shard_rows(kind, s, specs)
                        check(
                            len(subset) == len(specs[s::8])
                            and not (all_rows.keys() & subset.keys()),
                            "Missing or repeated ID",
                        )
                        all_rows.update(subset)
                    hits.update(ref.compare(specs, refs, all_rows))
                return dict(
                    model=str(ref.MODEL),
                    manifest_sha256=signature,
                    model_identity=identity,
                    benchmarks=hits,
                    score_sources=PROTOCOL_SHA,
                    shards=files,
                    bootstrap={
                        "replicates": 10000,
                        "seed": 20261129,
                        "unit": "example",
                    },
                    reference_runs={
                        n: {
                            k: str(WORK / "runs" / f"retention_{n}_{v[0]}")
                            for k, v in ref.PROTOCOL.items()
                        }
                        for n in ref.OLD_MODELS
                    },
                )

            publish(c, report, signature, RUN / "retention_comparison.json")
            c.update("complete")
        except BaseException as e:
            c.update("failed", error=type(e).__name__ + ": " + str(e))
            raise


def cpu_peer(rank, path, fail, rendezvoused=None, gate=None):
    c = Rendezvous(path, rank, 2, 0.03)
    try:
        c.join(5)
        c.update("running")
        if fail and rank == 1:
            raise RuntimeError("injected CPU test failure")
        if rank == 1 and gate is not None:
            rendezvoused.set()
            check(gate.wait(8), "CPU resume simulation was not released")
        write(
            path / f"node-{rank}-complete.json",
            {
                "manifest_sha256": "fixture",
                "rank": rank,
                "attempt_tokens": c.attempt_tokens(),
            },
        )
        publish(c, lambda: {"fixture": True}, "fixture", path / "test-report.json")
        c.update("complete")
    except Exception as e:
        c.update("failed", error=str(e))
        if not fail:
            raise


def cpu_checks():
    sources()
    result = {
        "sources_sha256": {n: sha(CODE / n) for n in ("run.py", *PROTOCOL_SHA)},
        "historical_scoring": {},
        "real_model_gate": {},
        "restart_and_barriers": {},
    }
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for kind, v in ref.PROTOCOL.items():
            specs, refs = ref.load_reference(kind)
            counts = {}
            for label in ref.OLD_MODELS:
                old = WORK / "runs" / f"retention_{label}_{v[0]}"
                counts[label] = sum(
                    extraction_check(kind, old / f"shard_{s}.jsonl") for s in range(8)
                )
                check(
                    counts[label] == len(specs),
                    "Wrong count for historical re-extraction",
                )
            totals = ref.compare(specs, refs, refs["sft"])
            check(
                all(
                    x["vs_sft"]["paired_95pct_interval_pp"] == [0.0, 0.0]
                    for x in totals.values()
                ),
                "Self-pair differs",
            )
            result["historical_scoring"][kind] = dict(
                rescored=counts, benchmarks=totals
            )
            # Genuine source batch and torn following response in a disposable directory.
            ref.OUT = tmp
            ref.MODEL = ref.OLD_MODELS["sft"]
            (tmp / kind).mkdir()
            p = tmp / kind / "shard_0.jsonl"
            base = WORK / "runs" / f"retention_sft_{v[0]}" / "shard_0.jsonl"
            with base.open("rb") as f:
                batch = b"".join(f.readline() for _ in range(v[2]))
                tail = f.readline() + f.readline()[:50]
            p.write_bytes(batch + tail)
            good = ref.shard_rows(kind, 0, specs, repair=True)
            assert (
                len(good) == v[2]
                and p.read_bytes() == batch
                and next(p.parent.glob("shard_0.interrupted-*")).read_bytes() == tail
            )
            result["restart_and_barriers"][kind + "_torn_tail_verified_batch"] = len(
                good
            )
        previous = WORK / "runs/peaRSFT"
        export = read(previous / "model/long_export.json")
        oldlong = read(previous / "long_results.json")
        b = dict(
            model=str(previous / "model"),
            eval_step=873,
            export_sha256=sha(previous / "model/long_export.json"),
        )
        check(
            read(previous / "training_verified.json")["steps"]
            == 873
            == export["checkpoint"]["step"]
            and oldlong["model_binding"]
            == read(previous / "long/publication-ack.json")
            == b,
            "Historical positive control changed",
        )
        try:
            verify_identity(previous)
        except ValueError as error:
            result["real_model_gate"] = {
                "previous_real_step": 873,
                "real_long500": oldlong["long500"],
                "observed_gate_rejection": str(error),
                "expected_new_step": STEP,
                "historical_export_sha256": b["export_sha256"],
            }
        else:
            raise ValueError("Old model passed new identity check")
        for fail in (False, True):
            scope = tmp / ("failure" if fail else "success")
            scope.mkdir()
            children = [
                multiprocessing.get_context("fork").Process(
                    target=cpu_peer, args=(r, scope, fail)
                )
                for r in range(2)
            ]
            for child in children:
                child.start()
            for child in children:
                child.join(timeout=10)
                if child.is_alive():
                    child.kill()
                    child.join()
                    raise TimeoutError("CPU rendezvous test")
                check(child.exitcode == 0, "CPU peer test crashed")
            states = [read(scope / f"node-{r}-attempt.json") for r in range(2)]
            if fail:
                check(
                    all(
                        s["state"] == "failed"
                        and "injected CPU test failure" in s["error"]
                        for s in states
                    ),
                    "Peer failure not propagated",
                )
            else:
                check(
                    all(s["state"] == "complete" for s in states)
                    and read(scope / "publication.json")
                    == read(scope / "publication-ack.json"),
                    "Missing ACK",
                )
            result["restart_and_barriers"][scope.name] = [s["state"] for s in states]
        scope = tmp / "success"
        old_pub = read(scope / "publication.json")
        old_ack = read(scope / "publication-ack.json")
        context = multiprocessing.get_context("fork")
        rendezvoused = context.Event()
        gate = context.Event()
        children = [
            context.Process(target=cpu_peer, args=(r, scope, False, rendezvoused, gate))
            for r in range(2)
        ]
        for child in children:
            child.start()
        try:
            check(rendezvoused.wait(5), "Resume rendezvous failed")
            deadline = time.monotonic() + 3
            while (
                read(scope / "node-0-complete.json")["attempt_tokens"]
                == old_pub["attempt_tokens"]
                and time.monotonic() < deadline
            ):
                time.sleep(0.03)
            fresh = read(scope / "node-0-complete.json")["attempt_tokens"]
            check(
                fresh != old_pub["attempt_tokens"]
                and not completions(scope, "fixture", fresh),
                "Stale peer completion accepted",
            )
            time.sleep(0.3)
            check(
                children[0].is_alive()
                and read(scope / "publication.json") == old_pub
                and read(scope / "publication-ack.json") == old_ack,
                "Earlier ACK released current workers",
            )
            gate.set()
            for child in children:
                child.join(5)
                check(child.exitcode == 0, "Restarted coordination did not complete")
            updated = read(scope / "publication.json")
            check(
                updated["attempt_tokens"] == fresh
                and read(scope / "publication-ack.json") == updated,
                "Fresh ACK absent",
            )
            result["restart_and_barriers"][
                "prior_success_receipts_with_same_manifest"
            ] = {
                "old_completions_could_not_publish": True,
                "old_ack_could_not_release_rank0": True,
                "both_fresh_tokens_acknowledged": True,
            }
        finally:
            gate.set()
            for child in children:
                if child.is_alive():
                    child.kill()
                child.join()
    assignments = [(k, s) for r in range(2) for wave in jobs(r, 2) for k, s, g in wave]
    check(
        len(set(assignments)) == len(assignments) == 16
        and all(
            {g for w in jobs(r, 2) for k, s, g in w} == set(range(8)) for r in range(2)
        ),
        "Shards/GPUs in two-node plan are not disjoint and exhaustive",
    )
    result["devices"] = {r: jobs(r, 2) for r in range(2)}
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", nargs="?", type=int, choices=(0, 1))
    p.add_argument("--nodes", type=int, choices=(1, 2), default=2)
    p.add_argument("--check-reference", action="store_true")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.check_reference:
        cpu_checks()
    elif args.rank is not None and args.rank < args.nodes:
        run(args.rank, args.nodes)
    else:
        p.error("Select rank 0/1 or --check-reference")
