"""Supervised Qwen3.5 training on raw multimodal robot conversations."""

from array import array
import json
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def rollout_chat_template(tokenizer):
    """Keep recorded reasoning in the history for both SFT and closed-loop generation."""
    template = tokenizer.get_chat_template()
    # The pinned Qwen3.5 template drops reasoning before the last user query
    # during serving. Teacher-forced training needs those recorded turns.
    gate = "{%- if loop.index0 > ns.last_query_index %}"
    if template.count(gate) == 1:
        return template.replace(gate, "{%- if true %}", 1)
    if "preserve_thinking" in template:
        return template
    raise ValueError("Unsupported Qwen3.5 chat template for preserving historical reasoning")


class AgenticRolloutDataset(Dataset):
    """Each JSONL record has uid, messages, and optional assistant indices in supervise."""

    def __init__(self, path, processor, max_length):
        self.path = Path(path)
        self.processor = processor
        self.max_length = int(max_length)
        if self.max_length <= 0:
            raise ValueError("model_max_length must be positive")
        tokenizer = processor.tokenizer
        self.template = rollout_chat_template(tokenizer)
        self.start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.assistant_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.empty_thinking = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

        self.offsets = array("Q")
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError(f"{self.path}: empty rollout JSONL")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            row = json.loads(stream.readline())
        uid = row["uid"]
        if not isinstance(uid, str) or not uid:
            raise ValueError(f"{self.path}: expected a nonempty string uid at byte {self.offsets[index]}")
        try:
            return self._encode(row)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{self.path}, rollout {uid}: {exc}") from exc

    def _encode(self, row):
        messages = row["messages"]
        assistants = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
        targets = row.get("supervise", assistants)
        if (not isinstance(targets, list) or not targets or any(type(i) is not int for i in targets)
                or len(set(targets)) != len(targets) or not set(targets).issubset(assistants)):
            raise ValueError("supervise must contain distinct indices of assistant messages")

        images = []
        for message in messages:
            role = message["role"]
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"Unsupported rollout role {role!r}")
            content = message["content"]
            if isinstance(content, str):
                continue
            if not isinstance(content, list):
                raise ValueError("Message content must be text or a list of text/image blocks")
            for block in content:
                if block["type"] == "text":
                    continue
                if block["type"] != "image" or role != "user":
                    raise ValueError("Only user messages may contain image blocks")
                with Image.open(self.path.parent / block["image"]) as image:
                    images.append(image.convert("RGB"))

        text = self.processor.tokenizer.apply_chat_template(
            messages, chat_template=self.template, tokenize=False,
            add_generation_prompt=False, preserve_thinking=True,
        )
        inputs = self.processor(
            text=[text], images=images or None, return_tensors="pt", add_special_tokens=False,
            return_mm_token_type_ids=True, padding=False, truncation=False,
        )
        ids = inputs["input_ids"][0]
        if len(ids) > self.max_length:
            raise ValueError(f"sequence length {len(ids)} exceeds model_max_length {self.max_length}")
        starts = (ids == self.start_id).nonzero().flatten().tolist()
        ends = (ids == self.end_id).nonzero().flatten().tolist()
        if len(starts) != len(messages) or len(ends) != len(messages):
            raise ValueError("Ambiguous chat boundaries in rollout")
        labels = torch.full_like(ids, -100)
        for i in targets:
            begin = starts[i] + len(self.assistant_header)
            end = ends[i]
            if ids[starts[i]:begin].tolist() != self.assistant_header or end <= begin:
                raise ValueError(f"Invalid assistant boundary at message {i}")
            # An assistant without recorded reasoning receives an empty thinking
            # prefix from the chat template. Only its actual answer is a target.
            if ids[begin:begin + len(self.empty_thinking)].tolist() == self.empty_thinking:
                begin += len(self.empty_thinking)
            if begin >= end:
                raise ValueError(f"Empty supervised assistant response at message {i}")
            labels[begin:end + 1] = ids[begin:end + 1]

        item = dict(input_ids=ids, labels=labels, mm_token_type_ids=inputs["mm_token_type_ids"][0])
        if images:
            item.update(pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"])
        return item


class AgenticRolloutCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        batch = {}
        for name, padding in (("input_ids", self.pad_id), ("labels", -100), ("mm_token_type_ids", 0)):
            batch[name] = pad_sequence([item[name] for item in items], batch_first=True, padding_value=padding)
        lengths = torch.tensor([len(item["input_ids"]) for item in items])
        batch["attention_mask"] = torch.arange(batch["input_ids"].shape[1])[None, :] < lengths[:, None]
        with_images = [item for item in items if "pixel_values" in item]
        if with_images:
            for name in ("pixel_values", "image_grid_thw"):
                batch[name] = torch.cat([item[name] for item in with_images], dim=0)
        return batch


def make_agentic_rollout_dataloader(cfg):
    from transformers import AutoProcessor

    options = cfg.datasets.vlm_data
    processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm)
    dataset = AgenticRolloutDataset(options.dataset_use, processor, options.model_max_length)
    return DataLoader(
        dataset,
        batch_size=int(options.per_device_batch_size),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(cfg.get("seed", 42))),
        num_workers=int(options.get("num_workers", 0)),
        collate_fn=AgenticRolloutCollator(processor.tokenizer.pad_token_id),
    )
