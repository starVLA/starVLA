"""Generate LIBERO arm and gripper commands from a StarRUA Hugging Face checkpoint."""

import json

from starRUA.eval_files.robot_tasks.starrua_libero_control import validate_action


# The prompt and camera labels use the LIBERO training protocol verbatim.
# Copyright contributors to the PEAR project, Apache-2.0. See PEAR-LICENSE and PEAR-NOTICE.
_SYSTEM_PROMPT = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

## ENVIRONMENT

{agentview}
- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points toward the top of its image and +y toward its right.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.

## TASK

"""
_STANDARD_AGENTVIEW = "- agentview: a fixed camera; the robot's base is at the top of its image, +x points toward the bottom of the image and +y toward its left."
_REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


class InvalidResponse(ValueError):
    """A completed turn cannot be executed. Keep its text for the episode record."""

    stop_reason = "invalid_response"

    def __init__(self, message, response):
        super().__init__(message)
        self.response = response


class GenerationLimit(InvalidResponse):
    """Decoding exhausted its token budget before the checkpoint's end-of-turn token."""

    def __init__(self, budget, response, *, context_exhausted):
        super().__init__(f"Turn reached its {budget}-token limit before end-of-turn", response)
        self.stop_reason = "context_limit" if context_exhausted else "generation_limit"


class PolicyContextLimit(ValueError):
    """The conversation and its camera frames no longer fit the model context."""


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_action(response):
    """Read one terminal fenced JSON command, excluding examples in the model's reasoning."""
    if "<think>" in response and "</think>" not in response:
        raise InvalidResponse("The model did not finish its reasoning", response)
    answer = response.rpartition("</think>")[2]
    blocks = answer.rstrip().split("```")
    if len(blocks) != 3 or blocks[2] or not blocks[1].startswith("json"):
        raise InvalidResponse("Expected one final fenced json action", response)
    try:
        action = json.loads(blocks[1].removeprefix("json"), object_pairs_hook=_unique_keys)
        validate_action(action)
    except (ValueError, OverflowError) as exc:
        raise InvalidResponse(str(exc), response) from exc
    return action


def _stop_token_ids(tokenizer, configured_eos):
    # Some Qwen exports declare only <|endoftext|>. SFT supervises <|im_end|>
    # after every action; continuing past it would let the model invent observations.
    turn_end = tokenizer.get_vocab().get("<|im_end|>")
    if turn_end is None:
        raise ValueError("The Qwen tokenizer must define <|im_end|>")
    eos = [configured_eos] if isinstance(configured_eos, int) else (configured_eos or [])
    return {turn_end, *eos}


class StarRUALiberoPolicy:
    """One loaded checkpoint with a fresh conversation for each LIBERO trial."""

    def __init__(
        self, model_path, *, device="cuda", max_new_tokens=8192, max_context_tokens=None, sample=False, seed=7,
    ):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        from starVLA.dataloader.agentic_dataset.agentic_rollout import rollout_chat_template

        if max_new_tokens < 1 or (max_context_tokens is not None and max_context_tokens < 1):
            raise ValueError("Token limits must be positive")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.template = rollout_chat_template(self.processor.tokenizer)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype="auto", attn_implementation="sdpa", device_map={"": device}
        ).eval()
        model_limit = self.model.config.text_config.max_position_embeddings
        self.context_limit = min(max_context_tokens or model_limit, model_limit)
        self.max_new_tokens = max_new_tokens
        self.stop_ids = _stop_token_ids(self.processor.tokenizer, self.model.generation_config.eos_token_id)
        self.sample = sample
        self.seed = seed
        self.messages = []
        self.images = []

    def reset(self, instruction, *, standard_camera=True):
        if self.sample:
            import torch

            # Each trial gets the same initial RNG state regardless of panel order.
            torch.manual_seed(self.seed)
        view = _STANDARD_AGENTVIEW if standard_camera else "- agentview: a fixed camera."
        prompt = _SYSTEM_PROMPT.replace("{agentview}", view)
        self.messages = [{"role": "system", "content": prompt + instruction + "\n"}]
        self.images = []

    def act(self, state, agentview, wrist):
        """Consume oriented RGB frames and measured state; return (assistant text, command)."""
        import torch
        from PIL import Image

        if not self.messages:
            raise RuntimeError("Call reset(instruction) before starting a trial")
        blocks = [{"type": "text", "text": json.dumps(state, allow_nan=False) + "\n\n" + _REMINDER}]
        for name, frame in (("agentview", agentview), ("wrist", wrist)):
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            self.images.append(image.convert("RGB"))
            blocks.extend(({"type": "text", "text": f"[{name}]"}, {"type": "image"}))
        self.messages.append({"role": "user", "content": blocks})
        text = self.processor.tokenizer.apply_chat_template(
            self.messages, chat_template=self.template, tokenize=False, add_generation_prompt=True,
            preserve_thinking=True, enable_thinking=True,
        )
        inputs = self.processor(
            text=[text], images=self.images, return_tensors="pt", add_special_tokens=False,
            return_mm_token_type_ids=True, truncation=False,
        )
        length = inputs["input_ids"].shape[1]
        budget = min(self.context_limit - length, self.max_new_tokens)
        if budget < 1:
            raise PolicyContextLimit(f"{length} input tokens exhaust the {self.context_limit}-token context")
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 0} if self.sample else {}
        with torch.inference_mode():
            sequence = self.model.generate(
                **inputs.to(self.model.device), max_new_tokens=budget, do_sample=self.sample, num_beams=1,
                eos_token_id=sorted(self.stop_ids), num_return_sequences=1, return_dict_in_generate=False,
                use_cache=True, **sampling,
            )[0, length:].tolist()
        finished = bool(sequence) and sequence[-1] in self.stop_ids
        decoded = self.processor.tokenizer.decode(
            sequence[:-1] if finished else sequence, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        # The generation prompt already supplied the opening thinking tag.
        response = "<think>\n" + decoded
        if not finished:
            raise GenerationLimit(budget, response, context_exhausted=budget < self.max_new_tokens)
        command = parse_action(response)
        self.messages.append({"role": "assistant", "content": response})
        return response, command
