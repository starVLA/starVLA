"""Qwen4 multimodal backbone for StarVLA action prediction."""

import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor

try:
    from transformers import AutoModelForMultimodalLM
except ImportError as _import_err:  # pragma: no cover
    AutoModelForMultimodalLM = None
    _QWEN4_IMPORT_ERROR = _import_err
else:
    _QWEN4_IMPORT_ERROR = None


class Qwen4VLInterface(nn.Module):
    def __init__(self, config):
        super().__init__()
        if AutoModelForMultimodalLM is None:
            raise ImportError(
                "AutoModelForMultimodalLM is not available in the installed `transformers` version. "
                "Install a Transformers build that supports `qwen4_moe`. "
                f"Original import error: {_QWEN4_IMPORT_ERROR}"
            )
        backbone = config.framework.qwenvl
        path = backbone.base_vlm
        hf_config = AutoConfig.from_pretrained(path)
        if hf_config.model_type != "qwen4_moe":
            raise ValueError(f"Expected qwen4_moe, got {hf_config.model_type!r}")
        self.model = AutoModelForMultimodalLM.from_pretrained(
            path,
            config=hf_config,
            dtype=torch.bfloat16,
            attn_implementation=backbone.get("attn_implementation", "sdpa"),
            use_kernels=False,
        )
        # StarVLA action heads read the text width from the backbone's top-level config.
        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.processor.tokenizer.padding_side = "left"
        vla_data = getattr(getattr(config, "datasets", None), "vla_data", None)
        self.prompt_template = vla_data.get("CoT_prompt", "{instruction}") if vla_data is not None else "{instruction}"

    def build_qwenvl_inputs(self, images, instructions, solutions=None):
        conversations = []
        if solutions is not None and len(solutions) != len(instructions):
            raise ValueError("Each instruction requires one solution")
        for index, (views, instruction) in enumerate(zip(images, instructions, strict=True)):
            content = [{"type": "image", "image": view} for view in views]
            content.append({"type": "text", "text": self.prompt_template.replace("{instruction}", instruction)})
            turns = [{"role": "user", "content": content}]
            if solutions is not None:
                turns.append({"role": "assistant", "content": [{"type": "text", "text": solutions[index]}]})
            conversations.append(turns)
        batch = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            padding=True,
            add_generation_prompt=solutions is None,
            return_dict=True,
            return_tensors="pt",
        )
        return batch.to(self.model.device)

    def iter_action_features(self, images, instructions):
        # Keep each robot observation independent. The reference Qwen4 forward
        # produces different features for a sample when other batch rows are present.
        for views, instruction in zip(images, instructions, strict=True):
            inputs = self.build_qwenvl_inputs([views], [instruction])
            hidden = self.model.model(**inputs, use_cache=False, output_hidden_states=False).last_hidden_state
            yield inputs["input_ids"], hidden

    def forward(self, **inputs):
        return self.model(**inputs)

    def generate(self, **inputs):
        return self.model.generate(**inputs)
