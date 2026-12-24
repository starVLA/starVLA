"""One GPU, one deterministic shard. Gold answers are never included in requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time


def extract(row, output):
    # Qwen's generation prompt already contains <think>. Do not grade incomplete reasoning.
    if "</think>" not in output:
        return None, "unclosed_thinking"
    final = output.rsplit("</think>", 1)[-1]
    if row["dataset"] == "gsm8k":
        m = re.search(r"#### (\-?[0-9\.\,]+)", final)
        return (m.group(1).replace(",", "").rstrip("."), "strict") if m else (None, "unparsed")
    if row["dataset"] == "mmlu_pro":
        # MMLU-Pro's extract_answer / extract_again / extract_final, without random guessing.
        for name, pattern in [
            ("answer_is", r"answer is \(?([A-J])\)?"),
            ("answer_colon", r".*[aA]nswer:\s*([A-J])"),
            ("last_letter", r"\b([A-J])\b(?!.*\b[A-J]\b)"),
        ]:
            m = re.search(pattern, final, re.DOTALL if name == "last_letter" else 0)
            if m:
                return m.group(1), name
        return None, "unparsed"
    raise ValueError(row["dataset"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cache_root = Path(os.environ.get("STARRUA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "starrua"))).expanduser()
    local = cache_root / f"retention_gpu_{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}"
    local.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(local/"triton")
    os.environ["VLLM_CACHE_ROOT"] = str(local/"vllm")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(local/"torch_extensions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(args.data)][args.shard::args.shards]
    if args.limit:
        rows = rows[:args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in output.open()} if output.exists() else set()
    rows = [r for r in rows if r["id"] not in done]
    if not rows:
        print("shard already complete", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    assert max(lengths)+8192 <= 32768, ("prompt too long", max(lengths))
    print(json.dumps({"planned": len(rows), "shard": args.shard, "max_prompt": max(lengths)}), flush=True)
    llm = LLM(model=args.model, tokenizer=args.model, tensor_parallel_size=1, dtype="bfloat16",
              max_model_len=32768, gpu_memory_utilization=0.60, max_num_seqs=32,
              max_num_batched_tokens=8192, enforce_eager=True, seed=12345,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})
    # A few-shot delimiter may occur inside Qwen's reasoning. Only EOS and the
    # token budget may end generation; string stops would silently clip it.
    sampling = SamplingParams(temperature=0.0, max_tokens=8192, seed=12345)
    started = time.monotonic()
    with output.open("a", buffering=1) as stream:
        for offset in range(0, len(rows), 32):
            outputs = llm.generate(prompts[offset:offset+32], sampling, use_tqdm=False)
            for row, prompt, generation in zip(rows[offset:offset+32], prompts[offset:offset+32], outputs):
                candidate = generation.outputs[0]
                prediction, method = extract(row, candidate.text)
                gold = row["answer"].replace(",", "").rstrip(".") if row["dataset"] == "gsm8k" else row["answer"]
                result = {"id": row["id"], "dataset": row["dataset"], "category": row["category"],
                          "gold": gold, "prediction": prediction, "correct": prediction == gold,
                          "extraction": method, "text": candidate.text, "finish_reason": candidate.finish_reason,
                          "stop_reason": candidate.stop_reason, "output_token_ids": list(candidate.token_ids),
                          "output_tokens": len(candidate.token_ids), "prompt_tokens": len(generation.prompt_token_ids),
                          "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "model": args.model}
                stream.write(json.dumps(result, ensure_ascii=False)+"\n")
            print(json.dumps({"shard": args.shard, "completed": min(offset+32, len(rows)),
                              "planned": len(rows), "seconds": round(time.monotonic()-started, 1)}), flush=True)
    print(json.dumps({"done": True, "shard": args.shard}), flush=True)


if __name__ == "__main__":
    main()
