from examples.simBenchmarks.Robocasa_tabletop.train_files import download_gr00t_ft_data as downloader


def test_download_uses_current_hub_arguments(monkeypatch, tmp_path):
    calls = []

    def download(repo_id, filename, *, repo_type, local_dir):
        calls.append((repo_id, filename, repo_type, local_dir))

    monkeypatch.setattr(downloader, "hf_hub_download", download)
    monkeypatch.setattr(downloader, "LOCAL_DIR", tmp_path)
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    assert downloader.download_with_retry("task/data.json", max_retries=1)
    assert calls == [(downloader.REPO_ID, "task/data.json", "dataset", tmp_path)]
