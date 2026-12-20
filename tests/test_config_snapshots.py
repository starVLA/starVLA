from omegaconf import OmegaConf

from starVLA.training.trainer_utils.config_tracker import wrap_config


def test_original_values_are_local_to_each_tracked_root():
    first = wrap_config(OmegaConf.create({"trainer": {"steps": 10}}))
    first.trainer.steps = 20
    second = wrap_config(OmegaConf.create({"trainer": {"steps": 30}}))
    assert second.trainer.steps == 30

    assert first.export_accessed_config() == {"trainer": {"steps": 10}}
    assert first.export_accessed_config(use_original_values=False) == {"trainer": {"steps": 20}}
    assert second.export_accessed_config() == {"trainer": {"steps": 30}}


def test_copy_does_not_reset_the_source_snapshot():
    original = wrap_config(OmegaConf.create({"seed": 1}))
    original.seed = 2
    clone = original.copy()
    assert clone.seed == 2
    assert clone.export_accessed_config() == {"seed": 2}
    assert original.export_accessed_config() == {"seed": 1}
