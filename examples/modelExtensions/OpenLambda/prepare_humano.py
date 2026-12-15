"""Prepare λ₀ metadata/statistics from selected HUMANO train datasets only.

Each --dataset is relative to --data-root, e.g. train/basic/G1WholebodyGroundBoxPickTeleop.
Statistics/splits are computed by openlambda; source episodes are never changed.
"""

import argparse
import json
import tempfile
from pathlib import Path


def source_metadata(root, dataset, embodiment_id):
    relative = Path(dataset)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "train":
        raise ValueError("Select a train/<suite>/<task> dataset, never evaluation data")
    directory = root / relative
    info = json.loads((directory / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise ValueError("This adapter requires HUMANO LeRobot v2.1 data")
    episodes = [
        json.loads(line) for line in (directory / "meta/episodes.jsonl").read_text().splitlines() if line.strip()
    ]
    return {
        "dataset_name": "humano_" + "__".join(relative.parts[1:]),
        "root_path": str(directory),
        "handler": "lambda0.data.domain_handler.humano:HumanoEpisodeHandler",
        "embodiment_id": int(embodiment_id),
        "action_space": "robot_sonic_dex3",
        "coordinate_contract": "humano_g1_sonic_dex3_v1",
        "fps": info["fps"],
        "data_path": info["data_path"],
        "video_path": info["video_path"],
        "chunks_size": info.get("chunks_size", 1000),
        "datalist": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--embodiment-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization-group", help="Explicitly share stats across selected tasks")
    parser.add_argument("--seed", type=int, default=20260920)
    args = parser.parse_args()
    if args.embodiment_id < 0:
        parser.error("embodiment-id must be non-negative and match the initialization checkpoint")
    from lambda0.data.prepare import main as prepare

    with tempfile.TemporaryDirectory(prefix="starvla-lambda0-") as temporary:
        temporary = Path(temporary)
        metas = temporary / "metadata"
        metas.mkdir()
        names = []
        for dataset in args.dataset:
            meta = source_metadata(args.data_root.resolve(), dataset, args.embodiment_id)
            name = meta["dataset_name"]
            if name in names:
                raise ValueError(f"Duplicate dataset: {name}")
            names.append(name)
            (metas / f"{name}.json").write_text(json.dumps(meta))
        source = temporary / "source.json"
        source.write_text(json.dumps({"stage": "posttrain", "data": {"metas_path": str(metas)}}))
        argv = [
            "--source-config",
            str(source),
            "--data-root",
            str(args.data_root.resolve()),
            "--output",
            str(args.output.resolve()),
            "--seed",
            str(args.seed),
        ]
        if args.normalization_group:
            groups = temporary / "groups.json"
            groups.write_text(json.dumps(dict.fromkeys(names, args.normalization_group)))
            argv += ["--normalization-groups", str(groups)]
        prepare(argv)


if __name__ == "__main__":
    main()
