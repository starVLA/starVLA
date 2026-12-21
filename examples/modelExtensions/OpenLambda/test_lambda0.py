"""CPU integration checks against the actual optional openlambda package.

The fixture shrinks Qwen/λ₀ dimensions; it never downloads a released checkpoint.
The processor fixture isolates model/batch compatibility from tokenizer assets.
"""

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("lambda0")

from examples.modelExtensions.OpenLambda.lambda0_bridge import (
    Lambda0Policy,
    dataset_contract,
    encode_examples,
    load_native,
    rgb_uint8,
)
from examples.modelExtensions.OpenLambda.lambda0_checkpoint import (
    export_checkpoint,
    load_starvla_policy,
    save_assets,
    verify_assets,
)
from examples.modelExtensions.OpenLambda.prepare_humano import source_metadata
from examples.simBenchmarks.HUMANO.eval_files.serve_lambda0 import (
    STATE_PARTS,
    HumanoLambda0Policy,
    pack_state,
)
from starVLA.dataloader.lambda0_datasets import make_lambda0_dataloader
from starVLA.model.framework import base_framework
from starVLA.model.framework.base_framework import build_framework


class ProcessorFixture:
    def __call__(self, *, images, language_instruction, proprio, proprio_valid_mask, **kwargs):
        from lambda0.models.state_conditioning import inject_discrete_state_into_instructions

        self.prompts = inject_discrete_state_into_instructions(
            language_instruction,
            proprio,
            proprio_valid_mask,
        )
        self.images = images
        size = len(images)
        return {
            "input_ids": torch.tensor([[1, 2, 3, 4]]).expand(size, -1),
            "attention_mask": torch.ones(size, 4, dtype=torch.long),
            "mm_token_type_ids": torch.zeros(size, 4, dtype=torch.int32),
            "pixel_values": None,
            "image_grid_thw": None,
        }

    def save_pretrained(self, destination):
        Path(destination).mkdir(parents=True, exist_ok=True)
        (Path(destination) / "processor_fixture.json").write_text('{"fixture": true}')


@pytest.fixture
def tiny_policy():
    from lambda0.models import Lambda0, Lambda0Config
    from lambda0.models.configuration_lambda0 import LAMBDA0_VARIANTS
    from transformers import Qwen3_5Config

    preset = {
        "model_id": "fixture",
        "vlm_hidden_size": 32,
        "num_hidden_layers": 2,
        "expert_hidden_size": 16,
        "expert_num_heads": 2,
    }
    qwen = Qwen3_5Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "layer_types": ["full_attention"] * 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 1,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        image_token_id=62,
        video_token_id=63,
    )
    torch.set_num_threads(2)
    with mock.patch.dict(LAMBDA0_VARIANTS, {"tiny": preset}):
        policy = Lambda0(Lambda0Config(qwen_config=qwen, num_domains=8, soft_prompt_length=2))
        yield policy


@pytest.fixture
def bundle(tmp_path, request):
    from lambda0.data.release_data import quantile_parameters

    directory = tmp_path / "bundle"
    (directory / "train").mkdir(parents=True)
    (directory / "stats").mkdir()
    space = getattr(request, "param", 5)
    name = "humano_fixture" if space == 5 else "simple_fixture"
    action_space = "robot_sonic_dex3" if space == 5 else "robot_g1_simple_sim"
    coordinates = "humano_g1_sonic_dex3_v1" if space == 5 else "psi_simple_absolute_v1"
    (directory / "manifest.json").write_text(
        json.dumps({
            "contract": "lambda0_velocity_v1",
            "datasets": {name: {}},
        })
    )
    meta = {
        "dataset_name": name,
        "action_space": action_space,
        "embodiment_id": 5,
        "coordinate_contract": coordinates,
    }
    (directory / "train" / f"{name}.json").write_text(json.dumps(meta))
    stats = {
        "schema_version": 1,
        "dataset_name": name,
        "action_space": action_space,
        "coordinate_contract": coordinates,
        "normalization_contract": "quantile_q01_q99_v1",
        "release_contract": "lambda0_velocity_v1",
        "method": "q01_q99",
    }
    for field, width in [("proprio", 46 if space == 5 else 32), ("action", 78 if space == 5 else 36)]:
        values = np.arange(4 * width, dtype=np.float32).reshape(4, width) / 100
        values[:, 0] = 0.74  # constant channel exercises upstream scale handling
        stats[field] = quantile_parameters(values, np.ones_like(values, dtype=bool), degenerate_span_threshold=1e-3)
    (directory / "stats" / f"{name}.json").write_text(json.dumps(stats))
    return directory


def example(space=5):
    state_dim, action_dim = (46, 78) if space == 5 else (32, 36)
    return {
        "image": [np.zeros((8, 8, 3), dtype=np.uint8)],
        "lang": "pick up the box",
        "state": np.linspace(-1, 1, state_dim, dtype=np.float32),
        "action": np.zeros((50, action_dim), dtype=np.float32),
        "action_space_id": space,
        "embodiment_id": 5,
        "normalization": "lambda0_q01_q99",
    }


def framework(tiny_policy, bundle, overrides=()):
    cfg = OmegaConf.create({
        "framework": {
            "name": "Lambda0",
            "module": "starVLA.model.framework.VLM4A.Lambda0",
            "lambda0": {"checkpoint": "fixture", "gradient_checkpointing": False},
        },
        "datasets": {"vla_data": {"bundle": str(bundle)}},
    })
    for key, value in overrides:
        OmegaConf.update(cfg, key, value, force_add=True)
    with (
        mock.patch("starVLA.model.framework.VLM4A.Lambda0.load_native", return_value=(tiny_policy, ProcessorFixture())),
        mock.patch("starVLA.model.framework.base_framework._auto_import_framework_modules", side_effect=AssertionError),
    ):
        return build_framework(cfg)


def test_state_order_and_wire_horizon():
    state = {}
    offset = 0
    for key, width in STATE_PARTS:
        state[key] = np.arange(offset, offset + width, dtype=np.float32)
        offset += width
    np.testing.assert_array_equal(pack_state(state), np.arange(46))
    upstream = mock.Mock()
    upstream.predict.return_value = np.arange(50 * 78).reshape(50, 78)
    policy = HumanoLambda0Policy(policy=upstream)
    actions = policy.predict(
        {"state": state, "image": {"ego_view": np.zeros((8, 8, 3))}, "instruction": "test", "inference_seed": 7}
    )
    assert actions.shape == (40, 78) and actions.dtype == np.float32
    np.testing.assert_array_equal(actions, upstream.predict.return_value[:40])
    np.testing.assert_array_equal(upstream.predict.call_args.args[1], np.arange(46))
    assert upstream.predict.call_args.kwargs == {"inference_seed": 7}
    policy.reset()
    upstream.reset.assert_called_once()
    state["left_hand"] = np.zeros(6)
    with pytest.raises(ValueError, match="left_hand"):
        pack_state(state)


def test_normalization_roundtrip_no_clipping(bundle):
    _, normalizer = dataset_contract(bundle, "humano_fixture", 5)
    values = np.linspace(-5, 5, 78, dtype=np.float32)[None]
    normalized = normalizer.normalize_action(values)
    assert abs(normalized).max() > 2.2
    np.testing.assert_allclose(normalizer.denormalize_action(normalized), values, atol=2e-6)
    with pytest.raises(ValueError):
        dataset_contract(bundle, "humano_fixture", 3)
    with pytest.raises(ValueError):
        dataset_contract(bundle, "../escape", 5)


def test_inference_only_bundle_requires_explicit_embodiment(bundle):
    with pytest.raises(ValueError, match="conflicts"):
        dataset_contract(bundle, "humano_fixture", 5, embodiment_id=7)
    (bundle / "train/humano_fixture.json").unlink()
    with pytest.raises(ValueError, match="explicit embodiment_id"):
        dataset_contract(bundle, "humano_fixture", 5)
    metadata, normalizer = dataset_contract(bundle, "humano_fixture", 5, embodiment_id=5)
    assert metadata["embodiment_id"] == 5
    assert normalizer.proprio_dim == 46
    # Missing metadata does not bypass checkpoint normalization identity checks.
    with pytest.raises(ValueError, match="action_space"):
        dataset_contract(bundle, "humano_fixture", 3, embodiment_id=7)


def test_shared_suite_normalization_is_checked(bundle):
    from examples.modelExtensions.OpenLambda.lambda0_bridge import validate_shared_normalization

    first, second = "humano_fixture", "humano_other"
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["datasets"][second] = {}
    manifest_path.write_text(json.dumps(manifest))
    for folder in ("train", "stats"):
        data = json.loads((bundle / folder / f"{first}.json").read_text())
        data["dataset_name"] = second
        (bundle / folder / f"{second}.json").write_text(json.dumps(data))
    validate_shared_normalization(bundle, first, [first, second], 5)
    path = bundle / "stats" / f"{second}.json"
    stats = json.loads(path.read_text())
    stats["action"]["scale"][0] += 1
    path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="different stats"):
        validate_shared_normalization(bundle, first, [second], 5)
    with pytest.raises(ValueError, match="No datasets"):
        validate_shared_normalization(bundle, first, [], 5)


@pytest.mark.parametrize("space,bundle", [(3, 3), (5, 5)], indirect=["bundle"])
def test_forward_gradients_and_upstream_prediction(tiny_policy, bundle, space):
    model = framework(tiny_policy, bundle)
    samples = [example(space)]
    encoded = encode_examples(tiny_policy, model.processor, samples, training=True)
    dimension = samples[0]["action"].shape[-1]
    assert encoded["action"].shape == (1, 50, tiny_policy.max_action_dim)
    assert not encoded["action_valid_mask"][..., dimension:].any()
    assert len(model.processor.prompts[0].split("State: ")[1].split(";")[0].split()) == samples[0]["state"].size
    torch.manual_seed(11)
    reference = tiny_policy(**encoded, **model.training_options)["loss"]
    torch.manual_seed(11)
    actual = model(samples)["action_loss"]
    torch.testing.assert_close(actual, reference)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    actual.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tiny_policy.action_expert.parameters())
    optimizer.step()
    infer_inputs = encode_examples(tiny_policy, model.processor, samples, training=False)
    expected = tiny_policy.generate_actions(**infer_inputs, steps=10, generator=torch.Generator().manual_seed(12))
    model.train()
    predicted = model.predict_action(
        samples, generator=torch.Generator().manual_seed(12), use_ddim=True, num_ddim_steps=20
    )["normalized_actions"]
    np.testing.assert_allclose(predicted, expected.detach().numpy(), atol=1e-6)
    assert model.training and tiny_policy.training
    samples[0]["action"] = samples[0]["action"][:40]
    with pytest.raises(ValueError, match="Expected action shape"):
        model(samples)


def test_seed_reset_and_single_normalization(tiny_policy, bundle):
    processor = ProcessorFixture()
    with mock.patch(
        "examples.modelExtensions.OpenLambda.lambda0_bridge.load_native", return_value=(tiny_policy, processor)
    ):
        # This constructor resolves checkpoint/data_bundle; point the bundle via a symlink.
        checkpoint = bundle.parent / "native"
        checkpoint.mkdir()
        (checkpoint / "data_bundle").symlink_to(bundle, target_is_directory=True)
        policy = Lambda0Policy(
            checkpoint, dataset="humano_fixture", action_space_id=5, device="cpu", dtype="float32", inference_steps=2
        )
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.arange(46, dtype=np.float32) / 100
    first = policy.predict(image, state, "test", inference_seed=9)
    second = policy.predict(image, state, "test", inference_seed=9)
    assert not np.array_equal(first, second)
    policy.reset()
    np.testing.assert_array_equal(first, policy.predict(image, state, "test", inference_seed=9))


@pytest.mark.parametrize("wrapped_checkpoint", [False, True])
def test_bfloat16_policy_preserves_upstream_rotary_buffers(tiny_policy, bundle, tmp_path, wrapped_checkpoint):
    from lambda0.models import Lambda0Processor

    native = tmp_path / "native_precision"
    tiny_policy.save_pretrained(native)
    (native / "data_bundle").symlink_to(bundle, target_is_directory=True)
    checkpoint = native
    if wrapped_checkpoint:
        run = tmp_path / "run_precision"
        checkpoint = run / "final_model/pytorch_model.pt"
        checkpoint.parent.mkdir(parents=True)
        save_assets(tiny_policy, ProcessorFixture(), bundle, run / "lambda0_assets")
        torch.save({"policy." + key: value for key, value in tiny_policy.state_dict().items()}, checkpoint)
    with mock.patch.object(Lambda0Processor, "from_pretrained", return_value=ProcessorFixture()):
        reference, _ = load_native(native, torch.bfloat16)
        policy = Lambda0Policy(checkpoint, dataset="humano_fixture", action_space_id=5, device="cpu", dtype="bfloat16")
    buffers = dict(policy.model.named_buffers())
    rotary = [(name, value) for name, value in reference.named_buffers() if "inv_freq" in name]
    assert rotary
    for name, value in rotary:
        assert buffers[name].dtype == value.dtype == torch.float32
        torch.testing.assert_close(buffers[name], value, rtol=0, atol=0)
    assert all(parameter.dtype == torch.bfloat16 for parameter in policy.model.parameters())


def test_checkpoint_roundtrip_strict_and_portable(tiny_policy, bundle, tmp_path):
    from lambda0.models import Lambda0Processor

    run = tmp_path / "run"
    weights = run / "final_model/pytorch_model.pt"
    weights.parent.mkdir(parents=True)
    assets = run / "lambda0_assets"
    save_assets(tiny_policy, ProcessorFixture(), bundle, assets)
    torch.save({"policy." + key: value for key, value in tiny_policy.state_dict().items()}, weights)
    with mock.patch.object(Lambda0Processor, "from_pretrained", return_value=ProcessorFixture()):
        loaded, _, loaded_bundle = load_starvla_policy(weights)
        loaded.to("cpu")  # Detect non-persistent buffers accidentally left on meta.
        assert loaded_bundle == assets / "data_bundle"
        for key, value in tiny_policy.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value)
        exported = tmp_path / "exported"
        export_checkpoint(weights, exported)
        restored, _ = load_native(exported)
        for key, value in tiny_policy.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)
        state = torch.load(weights, weights_only=True)
        state.pop(next(iter(state)))
        torch.save(state, weights)
        with pytest.raises(RuntimeError):
            load_starvla_policy(weights)
    (assets / "data_bundle/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        verify_assets(assets)


def test_rgb_and_framework_import_without_lambda():
    assert rgb_uint8(np.ones((4, 4, 3), dtype=np.float32)).max() == 255
    with pytest.raises(ValueError):
        rgb_uint8(np.full((4, 4, 3), np.nan))
    script = """
import sys
class BlockLambda:
    def find_spec(self, fullname, *args):
        if fullname == "lambda0" or fullname.startswith("lambda0."):
            raise AssertionError("Optional lambda0 imported eagerly")
sys.meta_path.insert(0, BlockLambda())
import starVLA.dataloader
import starVLA.model.framework.base_framework
assert not any(name.startswith("examples.") for name in sys.modules)
import starVLA.model.framework.VLM4A.Lambda0
import examples.modelExtensions.OpenLambda.lambda0_checkpoint
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_humano_parquet_video_to_training_batch(tmp_path):
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lambda0.data.domain_handler.humano import HumanoEpisodeHandler
    from lambda0.data.image_augmentation import ImageAugmentation
    from lambda0.data.prepare import main as prepare

    root = tmp_path / "data"
    dataset = "train/basic/fixture"
    directory = root / dataset
    (directory / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "fps": 10,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    (directory / "meta/info.json").write_text(json.dumps(info))
    (directory / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 4, "tasks": ["test"]}) + "\n"
    )
    (directory / "meta/tasks.jsonl").write_text('{"task_index": 0, "task": "test"}\n')
    state = np.arange(4 * 43, dtype=np.float32).reshape(4, 43)
    action = np.arange(4 * 78, dtype=np.float32).reshape(4, 78)
    table = pa.table({
        "observation.state": state.tolist(),
        "observation.projected_gravity": [[0.0, 0.0, -1.0]] * 4,
        "action.motion_token": action[:, :64].tolist(),
        "teleop.left_hand_joints": action[:, 64:71].tolist(),
        "teleop.right_hand_joints": action[:, 71:].tolist(),
        "task_index": [0] * 4,
    })
    parquet = directory / info["data_path"].format(episode_chunk=0, episode_index=0)
    parquet.parent.mkdir(parents=True)
    pq.write_table(table, parquet)
    video = directory / info["video_path"].format(
        episode_chunk=0, episode_index=0, video_key="observation.images.ego_view"
    )
    video.parent.mkdir(parents=True)
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for index in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), index * 30, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    meta = source_metadata(root, dataset, 5)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(meta))
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"stage": "posttrain", "data": {"metas_path": str(meta_path)}}))
    output = tmp_path / "prepared"
    prepare(["--source-config", str(source), "--data-root", str(root), "--output", str(output)])
    cfg = OmegaConf.create({
        "seed": 0,
        "datasets": {
            "vla_data": {
                "bundle": str(output),
                "data_root_dir": str(root),
                "per_device_batch_size": 1,
                "num_workers": 0,
            }
        },
    })
    loader = make_lambda0_dataloader(cfg)
    batch = next(iter(loader))
    assert isinstance(batch, list) and batch[0]["action"].shape == (50, 78)
    assert batch[0]["state"].shape == (46,) and len(batch[0]["image"]) == 1
    handler_meta = loader.dataset.reader.metas[meta["dataset_name"]]
    handler = HumanoEpisodeHandler(handler_meta, 1)
    raw = handler.sample_episode(
        0, num_actions=50, image_aug=ImageAugmentation(False), lang_aug_map=None, sample_index=2
    )
    np.testing.assert_allclose(handler.normalizer.denormalize_action(raw["action"].numpy())[0], action[2], atol=1e-4)
    np.testing.assert_allclose(handler.normalizer.denormalize_action(raw["action"].numpy())[-1], action[-1], atol=1e-4)
    assert raw["action_valid_mask"].all()  # upstream repeats terminal frame as valid
    with pytest.raises(ValueError, match="never evaluation"):
        source_metadata(root, "eval/basic/fixture", 5)


@pytest.mark.parametrize("bundle", [5, 3], indirect=True)
def test_native_trainer_step_and_artifacts(tiny_policy, bundle, tmp_path, monkeypatch):
    monkeypatch.setenv("STARVLA_DISABLE_DEEPSPEED", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    from torch.utils.data import DataLoader, IterableDataset

    from starVLA.dataloader.lambda0_datasets import collate_examples
    from starVLA.training import train_starvla

    space = 5 if (bundle / "train/humano_fixture.json").exists() else 3
    suite = "HUMANO" if space == 5 else "SIMPLE"

    class Stream(IterableDataset):
        def __iter__(self):
            while True:
                yield example(space)

    cfg = OmegaConf.load(f"examples/simBenchmarks/{suite}/train_files/lambda0/train.yaml")
    cfg.framework.lambda0.checkpoint = "fixture"
    cfg.framework.lambda0.gradient_checkpointing = False
    cfg.datasets.vla_data.bundle = str(bundle)
    cfg.datasets.vla_data.data_root_dir = str(tmp_path)
    cfg.run_root_dir = str(tmp_path / "runs")
    cfg.run_id = "smoke"
    cfg.trainer.max_train_steps = 1
    cfg.trainer.num_warmup_steps = 0
    cfg.trainer.eval_interval = 1
    cfg.trainer.save_interval = 1
    cfg.trainer.logging_frequency = 1
    before = {key: value.clone() for key, value in tiny_policy.state_dict().items()}
    loader = DataLoader(Stream(), batch_size=1, collate_fn=collate_examples)
    with (
        mock.patch("starVLA.model.framework.VLM4A.Lambda0.load_native", return_value=(tiny_policy, ProcessorFixture())),
        mock.patch.object(train_starvla, "build_dataloader", return_value=loader),
    ):
        train_starvla.main(cfg)
    run = Path(cfg.run_root_dir) / cfg.run_id
    verify_assets(run / "lambda0_assets")
    state = torch.load(run / "final_model/pytorch_model.pt", weights_only=True)
    assert (run / "checkpoints/steps_1_pytorch_model.pt").is_file()
    assert any(not torch.equal(value, state["policy." + key]) for key, value in before.items())

    # Evaluate the just-trained weights through both the wrapper loader and native export.
    from lambda0.models import Lambda0Processor

    dataset = "humano_fixture" if space == 5 else "simple_fixture"
    with mock.patch.object(Lambda0Processor, "from_pretrained", return_value=ProcessorFixture()):
        wrapped = Lambda0Policy(
            run / "final_model/pytorch_model.pt",
            dataset=dataset,
            action_space_id=space,
            device="cpu",
            dtype="float32",
            inference_steps=2,
        )
        exported = tmp_path / "trained-export"
        export_checkpoint(run / "final_model/pytorch_model.pt", exported)
        native = Lambda0Policy(
            exported, dataset=dataset, action_space_id=space, device="cpu", dtype="float32", inference_steps=2
        )
    sample = example(space)
    actual = wrapped.predict(sample["image"][0], sample["state"], sample["lang"], inference_seed=13)
    expected = native.predict(sample["image"][0], sample["state"], sample["lang"], inference_seed=13)
    np.testing.assert_array_equal(actual, expected)

    assets = run / "lambda0_assets" / "assets.sha256.json"
    snapshot = assets.read_bytes()
    cfg.trainer.is_resume = True
    cfg.trainer.max_train_steps = 2
    with (
        mock.patch("starVLA.model.framework.VLM4A.Lambda0.load_native", return_value=(tiny_policy, ProcessorFixture())),
        mock.patch.object(train_starvla, "build_dataloader", return_value=loader),
    ):
        train_starvla.main(cfg)
    assert (run / "checkpoints/steps_2_pytorch_model.pt").is_file()
    assert assets.read_bytes() == snapshot
    verify_assets(assets.parent)


def test_simulation_launchers_forward_arguments(tmp_path):
    capture = tmp_path / "args.json"
    interpreter = tmp_path / "fake python"
    interpreter.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "with open(os.environ['CAPTURE_ARGS'], 'w') as stream:\n"
        " json.dump({'args': sys.argv[1:], 'suite': os.environ.get('LAMBDA0_SUITE')}, stream)\n"
    )
    interpreter.chmod(0o755)
    env = dict(
        os.environ,
        CAPTURE_ARGS=str(capture),
        HUMANO_ROOT=str(tmp_path / "HUMANO checkout"),
        HUMANO_PYTHON=str(interpreter),
        LAMBDA0_PYTHON="/policy env/python",
        LAMBDA0_CHECKPOINT="/model directory",
        LAMBDA0_DATASET="fixture",
        EVAL_ROOT=str(tmp_path / "eval"),
        GPU_IDS="0,0",
        NUM_EPISODES="2",
        SEED="43",
    )
    subprocess.run(
        ["bash", "examples/simBenchmarks/HUMANO/eval_files/evaluate_lambda0_suite.sh", "basic", "ood/camera"],
        env=env,
        check=True,
    )
    captured = json.loads(capture.read_text())
    args = captured["args"]
    assert captured["suite"] == "basic"
    for key, value in {
        "--server-python": "/policy env/python",
        "--run-dir": "/model directory",
        "--seed": "43",
        "--gpu-ids": "0,0",
        "--num-episodes": "2",
        "--server-module": "examples.simBenchmarks.HUMANO.eval_files.serve_lambda0",
    }.items():
        assert args[args.index(key) + 1] == value
    env.update(OPENLAMBDA_ROOT="/upstream checkout", SIMPLE_PYTHON=str(interpreter))
    subprocess.run(
        [
            "bash",
            "examples/simBenchmarks/SIMPLE/eval_files/evaluate_lambda0.sh",
            "--task",
            "xmove_pick",
            "--output",
            "/new output",
        ],
        env=env,
        check=True,
    )
    args = json.loads(capture.read_text())["args"]
    assert args == ["/upstream checkout/scripts/eval_simple.py", "--task", "xmove_pick", "--output", "/new output"]


@pytest.mark.parametrize("bundle", [3], indirect=True)
def test_simple_parquet_video_to_training_batch(bundle, tmp_path):
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lambda0.data.image_augmentation import ImageAugmentation

    root = tmp_path / "simple-data"
    root.mkdir()
    states = np.arange(4 * 32, dtype=np.float32).reshape(4, 32) / 100
    actions = np.arange(4 * 36, dtype=np.float32).reshape(4, 36) / 100
    pq.write_table(pa.table({"states": states.tolist(), "action": actions.tolist()}), root / "episode_000000.parquet")
    with av.open(str(root / "episode_000000.mp4"), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for index in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), index * 30, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    path = bundle / "train/simple_fixture.json"
    meta = json.loads(path.read_text())
    meta.update(
        handler="lambda0.data.domain_handler.psi_simple:PsiSimpleHandler",
        root_path=str(root),
        storage_layout="episode_v2",
        fps=10,
        chunks_size=1000,
        data_path="episode_{episode_index:06d}.parquet",
        video_path="episode_{episode_index:06d}.mp4",
        normalization_path=str(bundle / "stats/simple_fixture.json"),
        datalist=[{"episode_index": 0, "length": 4, "task": "pick up the box"}],
    )
    path.write_text(json.dumps(meta))
    cfg = OmegaConf.create({
        "seed": 0,
        "datasets": {
            "vla_data": {"bundle": str(bundle), "data_root_dir": str(root), "per_device_batch_size": 1, "num_workers": 0}
        },
    })
    loader = make_lambda0_dataloader(cfg)
    loader.dataset.reader.image_aug = ImageAugmentation(False)
    batch = next(iter(loader))
    sample = batch[0]
    assert sample["state"].shape == (32,) and sample["action"].shape == (50, 36)
    assert sample["action_space_id"] == 3 and len(sample["image"]) == 1
    _, normalizer = dataset_contract(bundle, "simple_fixture", 3)
    raw_state = normalizer.denormalize_proprio(sample["state"])
    index = int(np.argmin(np.abs(states - raw_state).max(axis=1)))
    np.testing.assert_allclose(raw_state, states[index], atol=1e-6)
    raw_actions = normalizer.denormalize_action(sample["action"])
    expected = actions[np.minimum(np.arange(index + 1, index + 51), 3)]
    np.testing.assert_allclose(raw_actions, expected, atol=1e-6)
    assert sample["action_valid_mask"].all()


@pytest.mark.parametrize("bundle", [3, 5], indirect=True)
def test_framework_defaults_and_overrides(tiny_policy, bundle):
    simple = (bundle / "train/simple_fixture.json").exists()
    model = framework(
        tiny_policy,
        bundle,
        overrides=[
            ("framework.lambda0.inference_steps", 2),
            ("framework.lambda0.noise_samples", 3),
            ("framework.custom_note", "kept"),
        ],
    )
    assert model.action_horizon == 50
    assert model.config.framework.action_model.action_dim == (36 if simple else 78)
    assert model.config.framework.action_model.state_dim == (32 if simple else 46)
    assert model.inference_steps == 2
    assert model.training_options["action_expert_noise_samples"] == 3
    assert model.training_options["rtc_no_prefix_probability"] == 0.5
    assert model.config.framework.custom_note == "kept"


@pytest.mark.parametrize("bundle", [3, 5], indirect=True)
@pytest.mark.parametrize("key,value", [("action_horizon", 40), ("action_dim", 7), ("state_dim", 1)])
def test_dimension_mismatches_fail_before_model_loading(tiny_policy, bundle, key, value):
    # There is no valid model: reaching checkpoint loading would fail for a different reason.
    with pytest.raises(ValueError, match=f"framework.action_model.{key} must be"):
        framework(None, bundle, overrides=[(f"framework.action_model.{key}", value)])


def test_missing_checkpoint_is_explicit(tiny_policy, bundle):
    with pytest.raises(ValueError, match=r"Set framework\.lambda0\.checkpoint"):
        framework(None, bundle, overrides=[("framework.lambda0.checkpoint", None)])


def test_checkpoint_embodiment_mismatch_fails_at_startup(tiny_policy, bundle):
    path = bundle / "train/humano_fixture.json"
    meta = json.loads(path.read_text())
    meta["embodiment_id"] = 1000
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="outside the checkpoint"):
        framework(tiny_policy, bundle)


@pytest.mark.parametrize("suite", ["SIMPLE", "HUMANO"])
def test_training_launcher_is_location_independent(tmp_path, suite):
    repo = Path(__file__).resolve().parents[3]
    capture = tmp_path / "captured.json"
    interpreter = tmp_path / "model python"
    interpreter.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "with open(os.environ['CAPTURE_ARGS'], 'w') as f:\n"
        " json.dump({'args':sys.argv[1:], 'path':os.environ['PYTHONPATH'], "
        "'deepspeed':os.environ['STARVLA_DISABLE_DEEPSPEED']}, f)\n"
    )
    interpreter.chmod(0o755)
    script = repo / f"examples/simBenchmarks/{suite}/train_files/lambda0/train.sh"
    env = dict(os.environ, LAMBDA0_PYTHON=str(interpreter), CAPTURE_ARGS=str(capture))
    subprocess.run(["bash", str(script), "--run_id", "with spaces"], env=env, cwd=tmp_path, check=True)
    result = json.loads(capture.read_text())
    assert result["args"] == [
        "-m",
        "starVLA.training.train_starvla",
        "--config_yaml",
        str(script.with_name("train.yaml")),
        "--run_id",
        "with spaces",
    ]
    assert result["path"].split(os.pathsep)[0] == str(repo)
    assert result["deepspeed"] == "1"


def test_duplicate_training_datasets_are_rejected(tiny_policy, bundle):
    with pytest.raises(ValueError, match="dataset_names must not contain duplicates"):
        framework(
            tiny_policy, bundle, overrides=[("datasets.vla_data.dataset_names", ["humano_fixture", "humano_fixture"])]
        )


def test_inference_only_shared_suite_requires_and_checks_embodiment(bundle):
    from examples.modelExtensions.OpenLambda.lambda0_bridge import validate_shared_normalization

    first, second = "humano_fixture", "humano_other"
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["datasets"][second] = {}
    manifest_path.write_text(json.dumps(manifest))
    stats_path = bundle / "stats" / f"{second}.json"
    stats = json.loads((bundle / "stats" / f"{first}.json").read_text())
    stats["dataset_name"] = second
    stats_path.write_text(json.dumps(stats))
    (bundle / "train/humano_fixture.json").unlink()
    with pytest.raises(ValueError, match="explicit embodiment_id"):
        validate_shared_normalization(bundle, first, [first, second], 5)
    validate_shared_normalization(bundle, first, [first, second], 5, embodiment_id=5)
    stats["action"]["scale"][0] += 1
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="different stats"):
        validate_shared_normalization(bundle, first, [first, second], 5, embodiment_id=5)


def test_missing_midtrain_action_head_has_actionable_error(tiny_policy):
    from examples.modelExtensions.OpenLambda.lambda0_bridge import validate_policy_contract

    with mock.patch.object(tiny_policy.action_space, "specs", {3: tiny_policy.action_space.specs[3]}):
        with pytest.raises(ValueError, match="from_pretrained_or_vlm"):
            validate_policy_contract(tiny_policy, 5, 5)


def test_legacy_namespace_uses_auto_discovery():
    cfg = SimpleNamespace(framework=SimpleNamespace(name="Fixture"))
    factory = mock.Mock(return_value=object())
    with (
        mock.patch.dict(base_framework.FRAMEWORK_REGISTRY._registry, {"Fixture": factory}),
        mock.patch.object(base_framework, "_auto_import_framework_modules") as discover,
    ):
        result = base_framework.build_framework(cfg)
    discover.assert_called_once_with()
    factory.assert_called_once_with(cfg)
    assert result is factory.return_value


def test_explicit_module_avoids_unrelated_optional_imports():
    cfg = SimpleNamespace(framework=SimpleNamespace(name="Fixture", module="fixture.framework"))
    factory = mock.Mock(return_value=object())
    with (
        mock.patch.dict(base_framework.FRAMEWORK_REGISTRY._registry, {"Fixture": factory}),
        mock.patch.object(base_framework, "_auto_import_framework_modules", side_effect=AssertionError),
        mock.patch.object(base_framework.importlib, "import_module") as import_module,
    ):
        result = base_framework.build_framework(cfg)
    import_module.assert_called_once_with("fixture.framework")
    assert result is factory.return_value


@pytest.mark.parametrize("via_env", [False, True])
def test_humano_embodiment_reaches_policy_and_suite_check(monkeypatch, via_env):
    module = importlib.import_module("examples.simBenchmarks.HUMANO.eval_files.serve_lambda0")
    bridge = importlib.import_module("examples.modelExtensions.OpenLambda.lambda0_bridge")
    server = types.ModuleType("humano.policy.server")
    server.serve = mock.Mock()
    monkeypatch.setitem(sys.modules, "humano.policy.server", server)
    args = ["serve", "--checkpoint", "/checkpoint", "--dataset", "humano_basic__case", "--suite", "basic"]
    monkeypatch.delenv("LAMBDA0_EMBODIMENT_ID", raising=False)
    if via_env:
        monkeypatch.setenv("LAMBDA0_EMBODIMENT_ID", "5")
    else:
        args += ["--embodiment-id", "5"]
    monkeypatch.setattr(sys, "argv", args)
    with (
        mock.patch.object(module, "HumanoLambda0Policy") as policy,
        mock.patch.object(bridge, "read_bundle", return_value=(None, {"datasets": ["humano_basic__case"]})),
        mock.patch.object(bridge, "validate_shared_normalization") as validate,
    ):
        module.main()
    assert policy.call_args.kwargs["embodiment_id"] == 5
    assert validate.call_args.kwargs["embodiment_id"] == 5
    server.serve.assert_called_once()
