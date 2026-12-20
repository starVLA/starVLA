from examples.human2robots.UMI4Pretraining.tools import umi_pipeline as pipeline


def test_dry_run_preserves_download_status(tmp_path):
    args = pipeline.build_parser().parse_args(["download", "--dry-run"])
    plan = {"sample": {"source_type": "huggingface", "files": ["task/**"]}}
    status = tmp_path / "state" / "download_status.json"
    assert pipeline.command_download(plan, tmp_path, args) == 0
    assert not status.exists()

    pipeline.write_status(tmp_path, {"sources": {"sample": {"status": "downloaded"}}})
    original = status.read_bytes()
    assert pipeline.command_download(plan, tmp_path, args) == 0
    assert status.read_bytes() == original


def test_real_download_still_records_completion(tmp_path):
    args = pipeline.build_parser().parse_args(["download"])
    assert pipeline.command_download({}, tmp_path, args) == 0
    assert "finished_at" in pipeline.load_json(tmp_path / "state" / "download_status.json")
