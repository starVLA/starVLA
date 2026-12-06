"""Resolve the local checkpoint for a HUMANO suite."""

import argparse
from pathlib import Path

import yaml


def main():
    checkpoints = yaml.safe_load(Path(__file__).with_name("suite_checkpoints.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=sorted(checkpoints))
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint_root.expanduser() / checkpoints[args.suite]
    weight = checkpoint / "final_model/pytorch_model.pt"
    if not weight.is_file():
        weight = checkpoint / "final_model/model.safetensors"
    required = [checkpoint / "config.yaml", checkpoint / "dataset_statistics.json", weight]
    for path in required:
        if not path.is_file():
            parser.error(f"Missing {args.suite} checkpoint file: {path}")
    print(weight.resolve())


if __name__ == "__main__":
    main()
