"""Convert one native GR00T N1.7 checkpoint, preserving its tensor values and dtype.

Run from the repository root with `python -m examples.simBenchmarks.HUMANO.convert_checkpoint`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file

from starVLA.model.framework.VLM4A.CosmosGR00T import Cosmos_GR00T


def checkpoint_files(source):
    source = Path(source)
    index = source / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [source / name for name in names]
    return [source / "model.safetensors"]


def checkpoint_dtype(source):
    """Determine storage precision from tensors, not a possibly stale config dtype."""
    dtypes = set()
    for path in checkpoint_files(source):
        with safe_open(path, framework="pt", device="cpu") as tensors:
            dtypes.update(tensors.get_slice(key).get_dtype() for key in tensors.keys())
    if dtypes == {"BF16"}:
        return "bfloat16"
    if dtypes == {"F32"}:
        return "float32"
    raise ValueError(f"Expected uniform BF16 or FP32 checkpoint tensors; found {sorted(dtypes)}")


def verify_source_weights(model, source):
    """Reject any numerical/dtype change, including rounding or incompatible ties."""
    expected = model.state_dict()
    count = 0
    for path in checkpoint_files(source):
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                original, loaded = tensors.get_tensor(key), expected[native_checkpoint_key(key)]
                if original.dtype != loaded.dtype or not torch.equal(original, loaded.cpu()):
                    raise ValueError(f"Conversion changed source tensor: {key}")
                count += 1
    if count != len(expected):
        raise ValueError("The source checkpoint did not cover every model tensor")
    return count


def native_checkpoint_key(key):
    """Translate native names once during conversion, never during model execution."""
    for source, target in (("backbone.", "qwen_vl_interface."), ("action_head.", "action_model.")):
        if key.startswith(source):
            return target + key[len(source) :]
    return key


def read_native_metadata(source):
    source = Path(source)
    metadata_root = source if (source / "processor_config.json").exists() else source / "processor"
    metadata = {
        name: json.loads((metadata_root / f"{name}.json").read_text())
        for name in ("processor_config", "statistics", "embodiment_id")
    }
    return metadata, json.loads((source / "config.json").read_text())


def conversion_config(source, *, backbone_path=None, backbone_revision=None, data_mix="humano_basic", weight_dtype=None):
    """Translate the native schema into standard backbone, head and data configuration."""
    metadata, native = read_native_metadata(source)
    if native.get("model_type") != "Gr00tN1d7":
        raise ValueError("Expected a native Gr00tN1d7 checkpoint")
    if len(metadata["statistics"]) != 1:
        raise ValueError("HUMANO conversion requires a single embodiment")
    embodiment, stats = next(iter(metadata["statistics"].items()))
    processing = metadata["processor_config"]["processor_kwargs"]
    modalities = processing["modality_configs"][embodiment]
    if any(modalities[kind]["delta_indices"] != [0] for kind in ("video", "state", "language")):
        raise ValueError("HUMANO uses current-frame observations")
    if processing.get("apply_sincos_state_encoding") or not processing.get("use_albumentations"):
        raise ValueError("Unsupported native state/image processing recipe")
    if any(item["rep"] != "ABSOLUTE" for item in modalities["action"].get("action_configs") or []):
        raise ValueError("HUMANO conversion requires absolute actions")

    from examples.simBenchmarks.HUMANO.train_files.data_registry.data_config import HumanoDataConfig

    for kind in ("state", "action"):
        expected = getattr(HumanoDataConfig, f"{kind}_key_dims")
        actual = {f"{kind}.{key}": len(stats[kind][key]["mean"]) for key in modalities[kind]["modality_keys"]}
        if list(actual.items()) != list(expected.items()):
            raise ValueError(f"Checkpoint {kind} order/dimensions do not match HUMANO")

    transform = {
        "apply_to": [],
        "normalization_modes": {},
        "clip_ranges": {},
        "zero_indices": {},
        "inverse_clip_ranges": {},
    }
    shapes, ordered_stats = {}, {}
    for kind in ("state", "action"):
        shapes[kind], ordered_stats[kind] = {}, {}
        for key in modalities[kind]["modality_keys"]:
            full_key, group = f"{kind}.{key}", stats[kind][key]
            mean_keys = modalities[kind].get("mean_std_embedding_keys") or []
            mode = "mean_std" if key in mean_keys else ("q99" if processing.get("use_percentiles") else "min_max")
            transform["apply_to"].append(full_key)
            transform["normalization_modes"][full_key] = mode
            clipped = processing.get("clip_outliers", True) and (kind == "action" or key not in mean_keys)
            transform["clip_ranges"][full_key] = [-1.0, 1.0] if clipped else None
            if mode in ("q99", "min_max"):
                lo, hi = ("q01", "q99") if mode == "q99" else ("min", "max")
                transform["zero_indices"][full_key] = np.flatnonzero(np.isclose(group[hi], group[lo])).tolist()
                if kind == "action":
                    transform["inverse_clip_ranges"][full_key] = [-1.0, 1.0]
            if kind == "state" and processing.get("exclude_state"):
                transform["zero_indices"][full_key] = list(range(len(group["mean"])))
            shapes[kind][key] = {"absolute": True, "continuous": True, "shape": [len(group["mean"])]}
            ordered_stats[kind][key] = group

    dtype = weight_dtype or checkpoint_dtype(source)
    # Expand native defaults here; the model consumes ordinary CosmosGR00T capabilities.
    action = {
        "hidden_size": 1024,
        "max_num_embodiments": 32,
        "action_horizon": 40,
        "state_history_length": 1,
        "use_alternate_vl_dit": True,
        "attend_text_every_n_blocks": 2,
        "use_vl_layernorm": native.get("use_vlln", True),
        "use_vl_self_attention": True,
        "vl_self_attention_cfg": None,
        "add_pos_embed": True,
        "max_seq_len": 1024,
        "num_inference_timesteps": 4,
        "noise_beta_alpha": 1.5,
        "noise_beta_beta": 1.0,
        "noise_s": 0.999,
        "num_timestep_buckets": 1000,
        "state_dropout_prob": 0.8,
        "freeze_projector": not native.get("tune_projector", True),
        "freeze_diffusion_model": not native.get("tune_diffusion_model", True),
        "tune_vlln": True,
        "diffusion_model_cfg": {
            "positional_embeddings": None,
            "num_layers": 16,
            "num_attention_heads": 32,
            "attention_head_dim": 48,
            "norm_type": "ada_norm",
            "dropout": 0.2,
            "final_dropout": True,
            "output_dim": 1024,
            "interleave_self_attention": True,
        },
    }
    action.update({key: native[key] for key in action if key in native})
    action.update(
        {
            "action_model_type": "DiT-L",
            "action_dim": native.get("max_action_dim", 132),
            "state_dim": native.get("max_state_dim", 132),
            "use_multi_embodiment": True,
            "num_target_vision_tokens": 0,
            "use_future_tokens": False,
            "time_sampling": "scaled_beta",
            "use_encoder_attention_mask": False,
            "weight_dtype": dtype,
            "data_action_dim": sum(len(v["mean"]) for v in ordered_stats["action"].values()),
            "data_state_dim": sum(len(v["mean"]) for v in ordered_stats["state"].values()),
            "data_action_horizon": len(modalities["action"]["delta_indices"]),
            "embodiment_id": metadata["embodiment_id"][embodiment],
            "repeated_diffusion_steps": 1,
        }
    )
    action["diffusion_model_cfg"] = {
        **action["diffusion_model_cfg"],
        "cross_attention_dim": native.get("backbone_embedding_dim", 2048),
    }
    if action["action_horizon"] < action["data_action_horizon"]:
        raise ValueError("Native action horizon is shorter than the dataset action chunk")
    from starVLA.model.tools import has_flash_attn

    size = processing.get("shortest_image_edge") or processing["image_target_size"][0]
    fraction = processing.get("crop_fraction")
    if fraction is None:
        fraction = processing["image_crop_size"][0] / processing["image_target_size"][0]
    backbone = {
        "base_vlm": str(backbone_path or native["model_name"]),
        "initialize_from_config": True,
        "select_layer": native["select_layer"],
        "weight_dtype": dtype,
        "revision": backbone_revision,
        "padding_side": "left",
        "attn_implementation": "flash_attention_2" if native.get("use_flash_attention") and has_flash_attn() else "sdpa",
        "vl_hidden_dim": action["diffusion_model_cfg"]["cross_attention_dim"],
        "image_size": size,
        "crop_fraction": fraction,
        "pad_to_square": True,
        "add_generation_prompt": False,
        "formalize_language": processing.get("formalize_language", True),
        "tune_llm": native.get("tune_llm", False),
        "tune_visual": native.get("tune_visual", False),
        "tune_top_llm_layers": native.get("tune_top_llm_layers", 0),
    }
    cfg = OmegaConf.load(Path(__file__).parent / "train_files/gr00t/starvla_train.yaml")
    cfg.framework = {"name": "CosmosGR00T", "qwenvl": backbone, "action_model": action, "head_autocast_dtype": None}
    cfg.datasets.vla_data.data_mix = data_mix
    cfg.datasets.vla_data.data_root_dir = ""
    cfg.datasets.vla_data.state_action_transform = transform
    cfg.datasets.vla_data.dataset_metadata = {
        "statistics": ordered_stats,
        "modalities": {"video": {}, **shapes},
        "embodiment_tag": "new_embodiment",
    }
    cfg.trainer.pretrained_checkpoint = None
    cfg.trainer.max_train_steps = 1
    cfg.trainer.save_format = "pt"
    cfg.run_id = f"cosmos_gr00t_{data_mix}_finetune"
    return cfg


def load_for_conversion(source, *, backbone_path=None, backbone_revision=None, data_mix="humano_basic"):
    cfg = conversion_config(source, backbone_path=backbone_path, backbone_revision=backbone_revision, data_mix=data_mix)
    model = Cosmos_GR00T(cfg).eval()
    expected, seen = model.state_dict(), set()
    for path in checkpoint_files(source):
        state = {native_checkpoint_key(key): value for key, value in load_file(path).items()}
        for key, value in state.items():
            if key in seen or key not in expected or value.shape != expected[key].shape:
                raise ValueError(f"Duplicate, unexpected or incompatible native parameter: {key}")
        seen.update(state)
        model.load_state_dict(state, strict=False)
    if seen != set(expected):
        raise ValueError(f"Missing native checkpoint parameters: {sorted(set(expected) - seen)}")
    verify_source_weights(model, source)
    return model


def save_conversion_metadata(model, output, *, source, export_backbone_path=None):
    """Write configuration, statistics and provenance; also accepts models on meta tensors."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    cfg = OmegaConf.create(OmegaConf.to_container(model.config, resolve=True))
    if export_backbone_path is not None:
        cfg.framework.qwenvl.base_vlm = export_backbone_path
    metadata = cfg.datasets.vla_data.dataset_metadata
    stats, keys = {}, {}
    for kind in ("state", "action"):
        keys[kind] = list(metadata.modalities[kind])
        groups = metadata.statistics[kind]
        stats[kind] = {
            name: np.concatenate([np.asarray(groups[key][name]) for key in keys[kind]]).tolist()
            for name in ("mean", "std", "min", "max", "q01", "q99")
        }
    destination = output / "final_model"
    destination.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml")
    (output / "dataset_statistics.json").write_text(json.dumps({"humano": stats}, indent=2) + "\n")
    state = model.state_dict()
    report = {
        "source": source,
        "conversion_version": 4,
        "tensor_count": len(state),
        "key_mapping": {"backbone.": "qwen_vl_interface.", "action_head.": "action_model."},
        "weight_dtype": cfg.framework.qwenvl.weight_dtype,
        "source_model_type": "Gr00tN1d7",
        "checkpoint": "final_model/pytorch_model.pt",
        "state_keys": keys["state"],
        "action_keys": keys["action"],
        "state_dim": cfg.framework.action_model.data_state_dim,
        "action_dim": cfg.framework.action_model.data_action_dim,
    }
    (output / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def save_conversion(model, output, *, source, export_backbone_path=None):
    report = save_conversion_metadata(model, output, source=source, export_backbone_path=export_backbone_path)
    torch.save(model.state_dict(), Path(output) / "final_model/pytorch_model.pt")
    return report


def convert_checkpoint(
    source, output, *, backbone_path=None, backbone_revision=None, export_backbone_path=None, data_mix="humano_basic"
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    model = load_for_conversion(
        source, backbone_path=backbone_path, backbone_revision=backbone_revision, data_mix=data_mix
    )
    return save_conversion(model, output, source=str(source), export_backbone_path=export_backbone_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="One native checkpoint directory")
    parser.add_argument("--output", required=True, help="New starVLA run directory")
    parser.add_argument("--backbone-path", help="Cosmos directory or Hugging Face repo used for conversion")
    parser.add_argument("--backbone-revision", help="Pinned Cosmos revision for portable loading")
    parser.add_argument("--export-backbone-path", help="Portable Cosmos repo ID written to the exported config")
    parser.add_argument("--data-mix", default="humano_basic")
    args = parser.parse_args()
    print(
        json.dumps(
            convert_checkpoint(
                args.source,
                args.output,
                backbone_path=args.backbone_path,
                backbone_revision=args.backbone_revision,
                export_backbone_path=args.export_backbone_path,
                data_mix=args.data_mix,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
