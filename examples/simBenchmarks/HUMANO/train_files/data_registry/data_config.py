"""HUMANO data adapter using checkpoint-owned state/action transforms."""

from typing import ClassVar

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionTransform


class HumanoDataset(LeRobotSingleDataset):
    """Pack observations and actions using the checkpoint's normalization rules."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = self.data_cfg.get("state_action_transform") if self.data_cfg is not None else None
        self._state_action_transform = None
        if config is not None:
            config = OmegaConf.to_container(config, resolve=True)
            metadata = OmegaConf.to_container(self.data_cfg.dataset_metadata, resolve=True)
            self._state_action_transform = StateActionTransform(**config)
            self._state_action_transform.set_metadata(DatasetMetadata.model_validate(metadata))
            for kind in ("state", "action"):
                keys = [key for key in config["apply_to"] if key.startswith(kind + ".")]
                if list(self.modality_keys[kind]) != keys:
                    raise ValueError(f"Dataset {kind} order does not match the checkpoint")

    def _pack_sample(self, data):
        state_action = {
            key: torch.as_tensor(data[key], dtype=torch.float32)
            for kind in ("state", "action")
            for key in self.modality_keys[kind]
        }
        if self._state_action_transform is not None:
            state_action = self._state_action_transform.apply(state_action)
        return {
            "image": [np.asarray(data[key][0]) for key in self.modality_keys["video"]],
            "lang": data[self.modality_keys["language"][0]][0],
            "state": torch.cat([state_action[key] for key in self.modality_keys["state"]], dim=-1).numpy(),
            "action": torch.cat([state_action[key] for key in self.modality_keys["action"]], dim=-1).numpy(),
            "robot_tag": self.tag,
        }


class HumanoDataConfig:
    """Native G1 SONIC field order with optional checkpoint-owned normalization."""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    state_key_dims: ClassVar[dict[str, int]] = {
        "state.left_leg": 6,
        "state.right_leg": 6,
        "state.waist": 3,
        "state.left_arm": 7,
        "state.right_arm": 7,
        "state.left_hand": 7,
        "state.right_hand": 7,
        "state.projected_gravity": 3,
    }
    action_key_dims: ClassVar[dict[str, int]] = {
        "action.motion_token": 64,
        "action.left_hand_joints": 7,
        "action.right_hand_joints": 7,
    }
    state_keys = tuple(state_key_dims)
    action_keys = tuple(action_key_dims)

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=["video.ego_view"]),
            "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
            "state": ModalityConfig(delta_indices=[0], modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=list(range(40)), modality_keys=self.action_keys),
        }

    def transform(self):
        return ComposedModalityTransform(transforms=[])

    def make_dataset(self, *, dataset_name, **kwargs):
        return HumanoDataset(**kwargs)


ROBOT_TYPE_CONFIG_MAP = {"humano": HumanoDataConfig()}
SUITE_TASKS = {
    "basic": [
        "G1WholebodyTableApplePickTeleop",
        "G1WholebodyTablePlatePickTeleop",
        "G1WholebodyChairPushTeleop",
        "G1WholebodyDollyPushTeleop",
        "G1WholebodyChairSitTeleop",
        "G1WholebodyTableButtonPressTeleop",
        "G1WholebodyGroundBottlePickTeleop",
        "G1WholebodyGroundBoxPickTeleop",
        "G1WholebodyBallKickTeleop",
        "G1WholebodyGroundBasketPickTeleop",
    ],
    "advanced": [
        "G1WholebodyTableAppleToBasketTeleop",
        "G1WholebodyTablePlateToShelfTeleop",
        "G1WholebodyTableMilkToTrashCanTeleop",
        "G1WholebodyTableBreadToTrayTeleop",
        "G1WholebodyGroundBasketToTableTeleop",
        "G1WholebodyGroundBoxToTableTeleop",
        "G1WholebodyGroundBottleToTableTeleop",
        "G1WholebodyChairPushToTableTeleop",
        "G1WholebodyDollyPushToTableTeleop",
        "G1WholebodyTableEraserOutOfPenHolderTeleop",
    ],
    "condition": [
        "G1WholebodyConditionPlateToDrawerTeleop",
        "G1WholebodyConditionAppleToDrawerTeleop",
        "G1WholebodyConditionBottleToEmptyBoxTeleop",
        "G1WholebodyConditionAppleToFruitFreeBasketTeleop",
        "G1WholebodyConditionChairToTableAndSitTeleop",
        "G1WholebodyConditionBasketToTableAppleToBasketTeleop",
        "G1WholebodyConditionPeanutsToEmptyPlateOrTrayTeleop",
        "G1WholebodyConditionBreadToPlateOrTrayTeleop",
        "G1WholebodyConditionClearChairAndPushDollyTeleop",
        "G1WholebodyConditionBookToOccupiedShelfLayerTeleop",
    ],
    "goal": [
        "G1WholebodyGoalApplePlacementTeleop",
        "G1WholebodyGoalPlatePlacementTeleop",
        "G1WholebodyGoalBreadPlacementTeleop",
        "G1WholebodyGoalMilkPlacementTeleop",
        "G1WholebodyGoalObjectToBasketTeleop",
        "G1WholebodyGoalBookPlacementTeleop",
        "G1WholebodyGoalGroundBottlePlacementTeleop",
        "G1WholebodyGoalEraserPourTeleop",
        "G1WholebodyGoalStorageBoxPlacementTeleop",
        "G1WholebodyGoalFootballPlacementTeleop",
    ],
    "long": [
        "G1WholebodyLongTableAppleToDrawerTeleop",
        "G1WholebodyLongTablePlateToDrawerTeleop",
        "G1WholebodyLongBreadCakeToTrayTeleop",
        "G1WholebodyLongBreadToTrayAndLiftTeleop",
        "G1WholebodyLongCakeToPlateAndLiftTeleop",
        "G1WholebodyLongGroundBoxToDollyAndPushTeleop",
        "G1WholebodyLongChairPushAndSitTeleop",
        "G1WholebodyLongTableFootballToGroundAndKickTeleop",
        "G1WholebodyLongGroundBasketToTableAppleToBasketTeleop",
        "G1WholebodyLongGroundBoxToTableBottleToBoxTeleop",
        "G1WholebodyLongAppleBananaToBasketTeleop",
        "G1WholebodyLongBasketAppleToTableBananaToTrashCanTeleop",
        "G1WholebodyLongPeanutsFromCupToPlateTeleop",
        "G1WholebodyLongStorageBoxCakeToTableBreadToTrayTeleop",
        "G1WholebodyLongAppleToBasketThenBasketToGroundTeleop",
        "G1WholebodyLongHighTableAppleToLowTableDrawerTeleop",
        "G1WholebodyLongLowTablePlateToHighTableDrawerTeleop",
        "G1WholebodyLongMoveBoxThenChairToTableTeleop",
        "G1WholebodyTableBookToShelfTeleop",
        "G1WholebodyLongShelfBookToTableDrawerTeleop",
    ],
    "movement": [
        "G1WholebodyTableApplePickTeleop",
        "G1WholebodyTablePlatePickTeleop",
        "G1WholebodyChairPushTeleop",
        "G1WholebodyDollyPushTeleop",
        "G1WholebodyChairSitTeleop",
        "G1WholebodyTableButtonPressTeleop",
        "G1WholebodyGroundBottlePickTeleop",
        "G1WholebodyGroundBoxPickTeleop",
        "G1WholebodyBallKickTeleop",
        "G1WholebodyGroundBasketPickTeleop",
    ],
    "object": [
        "G1WholebodyTableSmallObjectPickTeleop",
        "G1WholebodyTableLargeObjectPickTeleop",
        "G1WholebodyTableObjectPickTeleop",
        "G1WholebodyGroundSmallObjectPickTeleop",
        "G1WholebodyGroundLargeObjectPickTeleop",
        "G1WholebodyGroundObjectPickTeleop",
        "G1WholebodyTableSmallObjectToBasketTeleop",
        "G1WholebodyTableLargeObjectToCabinetTeleop",
        "G1WholebodyTableObjectToTrashCanTeleop",
        "G1WholebodyFoodToTrayTeleop",
    ],
    "spatial": [
        "G1WholebodyTableApplePickTeleop",
        "G1WholebodyTablePlatePickTeleop",
        "G1WholebodyGroundBottlePickTeleop",
        "G1WholebodyGroundBoxPickTeleop",
        "G1WholebodyChairSitTeleop",
        "G1WholebodyDollyPushTeleop",
        "G1WholebodyChairPushTeleop",
        "G1WholebodyBallKickTeleop",
        "G1WholebodyTableButtonPressTeleop",
        "G1WholebodyGroundBasketPickTeleop",
        "G1WholebodyTableAppleToBasketTeleop",
        "G1WholebodyTablePlateToShelfTeleop",
        "G1WholebodyTableMilkToTrashCanTeleop",
        "G1WholebodyTableBreadToTrayTeleop",
        "G1WholebodyGroundBottleToTableTeleop",
        "G1WholebodyGroundBoxToTableTeleop",
        "G1WholebodyChairPushToTableTeleop",
        "G1WholebodyDollyPushToTableTeleop",
        "G1WholebodyTableEraserOutOfPenHolderTeleop",
        "G1WholebodyGroundBasketToTableTeleop",
    ],
}
DATASET_NAMED_MIXTURES = {
    f"humano_{suite}": [(f"train/{suite}/{task}", 1.0, "humano") for task in tasks]
    for suite, tasks in SUITE_TASKS.items()
}
DATASET_NAMED_MIXTURES["humano_all"] = [dataset for mixture in DATASET_NAMED_MIXTURES.values() for dataset in mixture]
DATASET_NAMED_MIXTURES["humano_box_lifting"] = [("train/basic/G1WholebodyGroundBoxPickTeleop", 1.0, "humano")]


def main():
    """Inspect one real raw sample without loading weights or starting training."""
    import argparse

    from omegaconf import OmegaConf

    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    cfg = OmegaConf.create(
        {
            "data_root_dir": args.data_root,
            "data_mix": "humano_box_lifting",
            "include_state": True,
            "state_action_dtype": "float32",
            "drop_incomplete_action_chunks": True,
            "video_backend": "torchvision_av",
        }
    )
    sample = get_vla_dataset(cfg).datasets[0][0]
    print(
        {
            "image": sample["image"][0].shape,
            "state": sample["state"].shape,
            "action": sample["action"].shape,
            "state_dtype": str(sample["state"].dtype),
        }
    )


if __name__ == "__main__":
    main()
