"""Compare an unpadded GR00T Box Lifting sample to its source Parquet."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="HUMANO root containing train/basic/")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=10)
    args = parser.parse_args()
    config = OmegaConf.load(Path(__file__).parent / "gr00t/starvla_train.yaml").datasets.vla_data
    config.data_root_dir = str(args.data_root)
    config.data_mix = "humano_box_lifting"  # Inspect raw fields from this single debug task.
    dataset = get_vla_dataset(config).datasets[0]
    sample_index = next(
        i for i, (episode, frame) in enumerate(dataset.all_steps) if (episode, frame) == (args.episode, args.frame)
    )
    expected_state = [
        "left_leg",
        "right_leg",
        "waist",
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
        "projected_gravity",
    ]
    expected_action = ["motion_token", "left_hand_joints", "right_hand_joints"]
    assert list(dataset.modality_keys["state"]) == [f"state.{key}" for key in expected_state]
    assert list(dataset.modality_keys["action"]) == [f"action.{key}" for key in expected_action]
    raw = dataset.get_step_data(args.episode, args.frame)
    sample = dataset[sample_index]
    task = dataset.dataset_path
    info = json.loads((task / "meta/info.json").read_text())
    modalities = json.loads((task / "meta/modality.json").read_text())
    parquet = task / info["data_path"].format(
        episode_index=args.episode, episode_chunk=args.episode // info["chunks_size"]
    )
    rows = pq.read_table(parquet).slice(args.frame, 40)
    np.testing.assert_array_equal(rows["frame_index"].to_numpy(), np.arange(args.frame, args.frame + 40))
    for modality, count in [("state", 1), ("action", 40)]:
        values = []
        for key in dataset.modality_keys[modality]:
            spec = modalities[modality][key.split(".", 1)[1]]
            column = spec.get("original_key", "observation.state" if modality == "state" else "action")
            values.append(np.asarray(rows[column].slice(0, count).to_pylist())[:, spec["start"] : spec["end"]])
        expected = np.concatenate(values, axis=-1).astype(np.float32)
        before_transform = np.concatenate([raw[key] for key in dataset.modality_keys[modality]], axis=-1)
        np.testing.assert_array_equal(before_transform.astype(np.float32), expected)
        np.testing.assert_array_equal(sample[modality], expected)
        assert sample[modality].dtype == np.float32
    assert sample["state"].shape == (1, 46) and sample["action"].shape == (40, 78)
    tasks = [json.loads(line) for line in (task / "meta/tasks.jsonl").read_text().splitlines()]
    instruction = next(row["task"] for row in tasks if row["task_index"] == rows["task_index"][0].as_py())
    assert sample["lang"] == instruction
    image = sample["image"][0]
    assert len(sample["image"]) == 1 and image.ndim == 3 and image.shape[-1] == 3
    assert image.dtype == np.uint8
    print(
        f"Episode {args.episode}, frames {args.frame}-{args.frame + 39}: raw named fields agree. "
        f"state={sample['state'].shape}, action={sample['action'].shape}, image={image.shape}, "
        f"instruction={instruction!r}"
    )


if __name__ == "__main__":
    main()
