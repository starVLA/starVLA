"""One GPU RealWorldQA shard; fixed paired protocol, original prompts, final-only grading."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time

MAX_PIXELS = 1048576
MIN_PIXELS = 65536


def load_mcq_extractor(reference):
    spec = importlib.util.spec_from_file_location("realworldqa_mcq_extract", reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_mcq_answer


def extract(row, output, extract_mcq_answer):
    if "</think>" not in output:
        return None, "unclosed_thinking"
    final = output.rsplit("</think>", 1)[-1].strip()
    if not final:
        return None, "empty_final"
    if row["answer_kind"] == "mcq":
        answer = extract_mcq_answer(final, choices=["A", "B", "C", "D"])
        return (answer, "lmms_mcq") if answer else (None, "unparsed_mcq")
    return final.lower().strip().rstrip("."), "lmms_open_exact"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    data = Path(args.data)
    reference = data.parent / "reference/realworldqa_mcq_extract.py"
    extract_mcq_answer = load_mcq_extractor(reference)
    cache_root = Path(os.environ.get("STARRUA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "starrua"))).expanduser()
    local = cache_root / f"retention_visual_gpu_{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}"
    local.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(local / "triton")
    os.environ["VLLM_CACHE_ROOT"] = str(local / "vllm")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(local / "torch_extensions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in data.open()][args.shard::args.shards]
    if args.limit:
        rows = rows[:args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in output.open()} if output.exists() else set()
    rows = [row for row in rows if row["id"] not in done]
    if not rows:
        print("shard already complete", flush=True)
        return
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    prompts = [processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    ) for row in rows]
    assert all(prompt.endswith("<think>\n") for prompt in prompts), "Unexpected thinking template"
    llm = LLM(
        model=args.model, tokenizer=args.model, tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=32768, gpu_memory_utilization=0.60, max_num_seqs=args.batch_size,
        max_num_batched_tokens=8192, enforce_eager=True, seed=12345,
        enable_prefix_caching=True, limit_mm_per_prompt={"image": 1, "video": 0},
        mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
    )
    # Question: occurs naturally inside reasoning. Only model EOS terminates early.
    sampling = SamplingParams(temperature=0.0, max_tokens=8192, seed=12345)
    started = time.monotonic()
    with output.open("a", buffering=1) as stream:
        for offset in range(0, len(rows), args.batch_size):
            batch_rows = rows[offset:offset + args.batch_size]
            batch_prompts = prompts[offset:offset + args.batch_size]
            requests, rgb_images = [], []
            for row, prompt in zip(batch_rows, batch_prompts):
                raw = (data.parent / row["image"]).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == row["image_sha256"]
                with Image.open(data.parent / row["image"]) as image:
                    rgb = image.convert("RGB")
                    rgb.load()
                rgb_images.append(rgb)
                requests.append({"prompt": prompt, "multi_modal_data": {"image": rgb}})
            generations = llm.generate(requests, sampling, use_tqdm=False)
            for row, prompt, generation in zip(batch_rows, batch_prompts, generations):
                candidate = generation.outputs[0]
                prediction, method = extract(row, candidate.text, extract_mcq_answer)
                gold = row["answer"].upper() if row["answer_kind"] == "mcq" else row["answer"].lower()
                result = {
                    "id": row["id"], "dataset": row["dataset"], "category": row["category"],
                    "answer_kind": row["answer_kind"], "gold": gold, "prediction": prediction,
                    "correct": prediction == gold, "extraction": method, "text": candidate.text,
                    "finish_reason": candidate.finish_reason, "stop_reason": candidate.stop_reason,
                    "output_tokens": len(candidate.token_ids), "output_token_ids": list(candidate.token_ids),
                    "prompt_tokens": len(generation.prompt_token_ids),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "image_sha256": row["image_sha256"], "model": args.model,
                    "max_pixels": MAX_PIXELS, "min_pixels": MIN_PIXELS,
                }
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            for rgb in rgb_images:
                rgb.close()
            print(json.dumps({"shard": args.shard, "completed": min(offset + args.batch_size, len(rows)),
                              "planned": len(rows), "seconds": round(time.monotonic() - started, 1)}), flush=True)
    print(json.dumps({"done": True, "shard": args.shard}), flush=True)


if __name__ == "__main__":
    main()
