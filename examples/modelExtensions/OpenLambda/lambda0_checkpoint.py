"""Portable λ₀ artifacts and strict export of native starVLA wrapper weights.

python -m examples.modelExtensions.OpenLambda.lambda0_checkpoint \
    --checkpoint RUN/final_model/pytorch_model.pt --output NEW_HF_DIRECTORY
"""

import argparse
import hashlib
import json
import shutil
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory


def asset_hashes(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "assets.sha256.json"
    }


def verify_assets(directory):
    directory = Path(directory)
    expected = json.loads((directory / "assets.sha256.json").read_text())
    if asset_hashes(directory) != expected:
        raise ValueError(f"Lambda0 assets changed or are incomplete: {directory}")
    return expected


def save_assets(policy, processor, bundle, destination, *, resume=False):
    """Save an asset snapshot, or verify and reuse it when resuming a run."""
    from examples.modelExtensions.OpenLambda.lambda0_bridge import read_bundle

    bundle, _ = read_bundle(bundle)
    destination = Path(destination)
    existing = destination.exists()
    if existing and not resume:
        raise FileExistsError(f"Refusing to replace existing Lambda0 assets: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".lambda0-assets-") as directory:
        staged = Path(directory) / "assets"
        staged.mkdir()
        policy.config.save_pretrained(staged)
        processor.save_pretrained(staged)
        (staged / "upstreams.lock.json").write_bytes(
            files("starVLA.model").joinpath("lambda0_upstreams.json").read_bytes()
        )
        if existing:
            saved = verify_assets(destination)
            expected = asset_hashes(staged)
            expected.update({f"data_bundle/{name}": digest for name, digest in asset_hashes(bundle).items()})
            if saved != expected:
                raise ValueError(f"Current Lambda0 assets differ from the run snapshot: {destination}")
            return
        shutil.copytree(bundle, staged / "data_bundle")
        (staged / "assets.sha256.json").write_text(json.dumps(asset_hashes(staged), indent=2) + "\n")
        staged.rename(destination)


def load_starvla_policy(checkpoint, assets=None):
    import torch
    from lambda0.models import Lambda0, Lambda0Config, Lambda0Processor

    checkpoint = Path(checkpoint).resolve()
    assets = Path(assets).resolve() if assets else checkpoint.parent.parent / "lambda0_assets"
    verify_assets(assets)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(checkpoint))
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not state or any(not key.startswith("policy.") for key in state):
        raise ValueError("Expected a Lambda0Framework state_dict containing only policy.* keys")
    state = {key[len("policy.") :]: value for key, value in state.items()}
    config = Lambda0Config.from_pretrained(str(assets))
    # Leave non-persistent buffers (e.g. rotary frequencies) on CPU; they are
    # absent from state_dict and would remain unusable on the meta device.
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        policy = Lambda0(config)
    policy.load_state_dict(state, strict=True, assign=True)
    return policy, Lambda0Processor.from_pretrained(str(assets)), assets / "data_bundle"


def export_checkpoint(checkpoint, output, assets=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Export destination must be new: {output}")
    policy, processor, bundle = load_starvla_policy(checkpoint, assets)
    policy.save_pretrained(output, safe_serialization=True)
    processor.save_pretrained(output)
    shutil.copytree(bundle, output / "data_bundle")
    shutil.copyfile(bundle.parent / "upstreams.lock.json", output / "upstreams.lock.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, args.assets)


if __name__ == "__main__":
    main()
