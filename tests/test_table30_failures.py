import sys
from unittest.mock import Mock

import pytest

from examples.realRobots.RoboChallenge_table30v2.train_files import download_table30v2 as downloader


@pytest.mark.parametrize("failure", ["network", "tar", "metadata"])
def test_failed_task_sets_exit_status_but_next_task_runs(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(sys, "argv", ["download", "--raw-root", str(tmp_path)])
    monkeypatch.setattr(downloader, "list_task_parts", lambda: {"a": ["first"], "b": ["second"]})
    seen = []

    def download(repo, name, **kwargs):
        seen.append(name)
        if name == "first" and failure == "network":
            raise OSError("offline")
        part = tmp_path / name
        part.write_bytes(b"sample")
        return str(part)

    def extract(command):
        if "a.tar" in command[2]:
            return int(failure == "tar")
        metadata = tmp_path / "b" / "meta"
        metadata.mkdir(parents=True)
        (metadata / "task_info.json").write_text("{}")
        return 0

    monkeypatch.setattr(downloader, "hf_hub_download", download)
    monkeypatch.setattr(downloader.subprocess, "call", extract)
    with pytest.raises(SystemExit) as error:
        downloader.main()
    assert error.value.code == 1
    assert seen == ["first", "second"]
    assert not (tmp_path / "b.tar").exists()


def test_completed_task_is_still_skipped(tmp_path, monkeypatch):
    metadata = tmp_path / "a" / "meta"
    metadata.mkdir(parents=True)
    (metadata / "task_info.json").write_text("{}")
    download = Mock()
    monkeypatch.setattr(downloader, "hf_hub_download", download)
    downloader.download_task("a", ["first"], tmp_path)
    download.assert_not_called()
