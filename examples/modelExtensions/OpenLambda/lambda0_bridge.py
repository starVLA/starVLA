"""Shared λ₀ contracts. Importing this module does not import openlambda.

The optional dependency is distributed as lambda0-vla and imported as lambda0.
Keep model, processor and normalization implementations owned by that package.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

SIM_SPACES = {
    5: ("robot_sonic_dex3", 46, 78, "humano_g1_sonic_dex3_v1"),
    3: ("robot_g1_simple_sim", 32, 36, "psi_simple_absolute_v1"),
}


def upstream_classes():
    try:
        from lambda0.models import Lambda0, Lambda0Processor
    except ImportError as exc:
        raise ImportError(
            "Lambda0 requires its own Python 3.11/3.12 environment. See examples/modelExtensions/OpenLambda/README.md."
        ) from exc
    return Lambda0, Lambda0Processor


def load_native(checkpoint, dtype=torch.float32):
    """Load the exact released architecture; do not extend its action heads."""
    model_cls, processor_cls = upstream_classes()
    checkpoint = Path(checkpoint).resolve()
    model, info = model_cls.from_pretrained(
        str(checkpoint),
        dtype=dtype,
        output_loading_info=True,
    )
    errors = {
        key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)
    }
    if errors:
        raise ValueError(f"Lambda0 checkpoint did not load exactly: {errors}")
    if model.config.num_actions != 50:
        raise ValueError("Lambda0 simulation integration requires a 50-frame model")
    return model, processor_cls.from_pretrained(str(checkpoint))


def read_bundle(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("contract") != "lambda0_velocity_v1" or not manifest.get("datasets"):
        raise ValueError("Expected a prepared Lambda0 velocity data bundle")
    return bundle, manifest


def dataset_contract(bundle, dataset_name, action_space_id, *, embodiment_id=None):
    """Resolve checkpoint-owned metadata and stats, never infer IDs from a suite."""
    from lambda0.data.normalization import DatasetNormalizer

    bundle, manifest = read_bundle(bundle)
    if Path(dataset_name).name != dataset_name or dataset_name not in manifest["datasets"]:
        raise ValueError(f"Unknown bundle dataset: {dataset_name!r}")
    name, state_dim, action_dim, coordinates = SIM_SPACES[int(action_space_id)]
    metadata_path = bundle / "train" / f"{dataset_name}.json"
    if metadata_path.is_file():
        meta = json.loads(metadata_path.read_text())
        if embodiment_id is not None and int(embodiment_id) != int(meta["embodiment_id"]):
            raise ValueError("Explicit embodiment_id conflicts with the checkpoint metadata")
    else:
        # SIMPLE and per-suite HUMANO inference releases omit train/*.json. The caller
        # must supply the documented ID; action-space IDs do not identify it.
        if embodiment_id is None:
            raise ValueError("Checkpoint has no training metadata; supply an explicit embodiment_id for inference")
        meta = {
            "action_space": name,
            "action_space_id": int(action_space_id),
            "coordinate_contract": coordinates,
            "embodiment_id": int(embodiment_id),
        }
    if meta["action_space"] != name or int(meta.get("action_space_id", action_space_id)) != int(action_space_id):
        raise ValueError(f"Dataset {dataset_name} does not use {name}")
    if meta["coordinate_contract"] != coordinates:
        raise ValueError(f"Dataset {dataset_name} has a different coordinate contract")
    normalizer = DatasetNormalizer(
        bundle / "stats" / f"{dataset_name}.json",
        dataset_name,
        expected_action_space=name,
        expected_coordinate_contract=coordinates,
        expected_normalization_contract="quantile_q01_q99_v1",
        action_dim=action_dim,
        proprio_dim=state_dim,
    )
    return meta, normalizer


def validate_policy_contract(policy, action_space_id, embodiment_id):
    name, state_dim, action_dim, _ = SIM_SPACES[int(action_space_id)]
    if int(action_space_id) not in policy.action_space.specs:
        raise ValueError(
            f"Checkpoint has no {name} action head. Use a target benchmark checkpoint "
            "or initialize the missing head with upstream Lambda0.from_pretrained_or_vlm before training."
        )
    spec = policy.action_space.specs[int(action_space_id)]
    if (spec.name, spec.proprio_dim, spec.action_dim) != (name, state_dim, action_dim):
        raise ValueError("Model action-space specification differs from the simulation contract")
    if policy.config.num_actions != 50:
        raise ValueError("Expected model horizon 50")
    if policy.config.training_contract != "lambda0_velocity_v1":
        raise ValueError("Simulation bundles require a lambda0_velocity_v1 checkpoint")
    if not 0 <= int(embodiment_id) < policy.config.num_domains:
        raise ValueError("embodiment_id is outside the checkpoint's learned domain table")


def training_datasets(data):
    """Resolve a complete training bundle with one simulation action space."""
    bundle, manifest = read_bundle(data.bundle)
    names = list(data.get("dataset_names") or manifest["datasets"])
    if len(names) != len(set(names)):
        raise ValueError("dataset_names must not contain duplicates")
    datasets = {}
    spaces = set()
    for name in names:
        if Path(name).name != name or name not in manifest["datasets"]:
            raise ValueError(f"Unknown bundle dataset: {name!r}")
        meta = json.loads((bundle / "train" / f"{name}.json").read_text())
        space = next((key for key, spec in SIM_SPACES.items() if spec[0] == meta["action_space"]), None)
        if space is None:
            raise ValueError("Only HUMANO and SIMPLE simulation bundles are supported")
        datasets[name], _ = dataset_contract(bundle, name, space)
        spaces.add(space)
    if len(spaces) != 1:
        raise ValueError("Use a single simulation action space per Lambda0 training run")
    return bundle, datasets, spaces.pop()


def validate_shared_normalization(bundle, reference_name, dataset_names, action_space_id, *, embodiment_id=None):
    """A suite server may bind one key only if all selected tasks are equivalent."""
    reference, norm = dataset_contract(bundle, reference_name, action_space_id, embodiment_id=embodiment_id)
    if not dataset_names:
        raise ValueError("No datasets selected for shared-normalization validation")
    for name in dataset_names:
        metadata, other = dataset_contract(bundle, name, action_space_id, embodiment_id=embodiment_id)
        identical = int(reference["embodiment_id"]) == int(metadata["embodiment_id"])
        identical = identical and all(
            np.array_equal(getattr(norm, key), getattr(other, key))
            for key in ("action_q01", "action_scale", "proprio_q01", "proprio_scale")
        )
        if not identical:
            raise ValueError(f"{name} and {reference_name} cannot share one policy server: different stats/embodiment")


def encode_examples(policy, processor, examples, *, training):
    """Encode already normalized samples using upstream masks and processor.

    Lists deliberately retain the real action dimension for starVLA validation.
    Padding only happens at this model boundary, using checkpoint dimensions.
    """
    from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator

    if not examples:
        raise ValueError("Empty Lambda0 batch")
    spaces = {int(sample["action_space_id"]) for sample in examples}
    if len(spaces) != 1:
        raise ValueError("Lambda0 simulation batches must use one action space")
    space = spaces.pop()
    _, state_dim, action_dim, _ = SIM_SPACES[space]
    samples = []
    for example in examples:
        if example.get("normalization") != "lambda0_q01_q99":
            raise ValueError("Lambda0 examples must explicitly declare checkpoint-normalized state/actions")
        validate_policy_contract(policy, space, example["embodiment_id"])
        state = torch.as_tensor(example["state"], dtype=torch.float32).reshape(-1)
        if state.shape != (state_dim,):
            raise ValueError(f"Expected state width {state_dim}, got {tuple(state.shape)}")
        action = torch.as_tensor(example["action"], dtype=torch.float32) if training else torch.zeros(50, action_dim)
        if action.shape != (50, action_dim):
            raise ValueError(f"Expected action shape (50, {action_dim}), got {tuple(action.shape)}")
        sample = {
            "proprio": state,
            "action": action,
            "action_space_id": space,
            "embodiment_id": int(example["embodiment_id"]),
            "proprio_valid_mask": (
                torch.as_tensor(
                    example.get("proprio_valid_mask", torch.ones(state_dim)),
                    dtype=torch.bool,
                ).reshape(-1)
            ),
        }
        if training and "action_valid_mask" in example:
            sample["action_valid_mask"] = example["action_valid_mask"]
        samples.append(sample)
    batch = HeterogeneousActionCollator(policy.max_action_dim, policy.max_proprio_dim)(samples)
    encoded = processor(
        images=[example["image"] for example in examples],
        language_instruction=[example["lang"] for example in examples],
        proprio=batch["proprio"],
        proprio_valid_mask=batch["proprio_valid_mask"],
        state_conditioning_mode=policy.config.state_conditioning_mode,
        state_discrete_bins=policy.config.state_discrete_bins,
    )
    keys = ["proprio", "proprio_valid_mask", "embodiment_id", "action_space_id"]
    if training:
        keys += ["action", "action_valid_mask"]
    encoded.update({key: batch[key] for key in keys})
    device = next(policy.parameters()).device
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}


def rgb_uint8(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite HWC RGB image")
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating) and image.min() >= 0 and image.max() <= 1:
        return np.rint(image * 255).astype(np.uint8)
    raise ValueError("RGB must be uint8 [0,255] or floating point [0,1]")


class Lambda0Policy:
    """Inference on raw simulation observations with checkpoint-owned normalization."""

    def __init__(
        self,
        checkpoint,
        *,
        dataset,
        action_space_id,
        device="cuda:0",
        dtype="bfloat16",
        inference_steps=10,
        seed=42,
        embodiment_id=None,
    ):
        self.device = torch.device(device)
        self.dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        self.steps = int(inference_steps)
        if self.steps <= 0:
            raise ValueError("inference_steps must be positive")
        self.seed = int(seed)
        self.space = int(action_space_id)
        self.dataset = dataset
        checkpoint = Path(checkpoint).resolve()
        if checkpoint.is_file():
            from examples.modelExtensions.OpenLambda.lambda0_checkpoint import load_starvla_policy

            self.model, self.processor, bundle = load_starvla_policy(checkpoint)
            # Cast learned parameters only. Non-persistent rotary-frequency
            # buffers must retain the precision chosen by the upstream model.
            for parameter in self.model.parameters():
                if parameter.is_floating_point():
                    parameter.data = parameter.data.to(dtype=self.dtype)
        else:
            self.model, self.processor = load_native(checkpoint, self.dtype)
            bundle = checkpoint / "data_bundle"
        meta, self.normalizer = dataset_contract(bundle, dataset, self.space, embodiment_id=embodiment_id)
        self.bundle = bundle
        self.embodiment = int(meta["embodiment_id"])
        validate_policy_contract(self.model, self.space, self.embodiment)
        self.model.to(device=self.device).eval()
        self.reset()

    def reset(self):
        # HUMANO supplies an episode-level inference seed. Preserve the generator
        # across requests in that episode, then rewind it on reset.
        self._generator = None
        self._episode_seed = None

    @torch.inference_mode()
    def predict(self, image, state, instruction, *, inference_seed=None):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A non-empty task instruction is required")
        seed = self.seed if inference_seed is None else int(inference_seed)
        if seed < 0:
            raise ValueError("Inference seed must be non-negative")
        if self._generator is None or seed != self._episode_seed:
            self._episode_seed = seed
            self._generator = torch.Generator(device=self.device).manual_seed(seed)
        state = self.normalizer.normalize_proprio(np.asarray(state, dtype=np.float32))
        example = {
            "image": [rgb_uint8(image)],
            "state": state,
            "lang": instruction,
            "action_space_id": self.space,
            "embodiment_id": self.embodiment,
            "normalization": "lambda0_q01_q99",
        }
        inputs = encode_examples(self.model, self.processor, [example], training=False)
        context = (
            torch.autocast("cuda", dtype=self.dtype)
            if self.device.type == "cuda" and self.dtype != torch.float32
            else nullcontext()
        )
        with context:
            normalized = self.model.generate_actions(**inputs, steps=self.steps, generator=self._generator)
        actions = self.normalizer.denormalize_action(normalized[0].float().cpu().numpy())
        if actions.shape != (50, self.normalizer.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid Lambda0 output: {actions.shape}")
        return actions
