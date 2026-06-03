from __future__ import annotations

from pathlib import Path

import pytest

from handos.models import ensure_model


def test_ensure_model_returns_cached_without_download(tmp_path):
    target = tmp_path / "hand_landmarker.task"
    target.write_bytes(b"fake-model")
    calls = []

    def fake_download(url, dest):
        calls.append(url)

    path = ensure_model(models_dir=tmp_path, downloader=fake_download)
    assert path == target
    assert calls == []  # already present -> no download


def test_ensure_model_downloads_when_missing(tmp_path):
    calls = []

    def fake_download(url, dest):
        calls.append((url, Path(dest)))
        Path(dest).write_bytes(b"downloaded")

    path = ensure_model(models_dir=tmp_path, downloader=fake_download)
    assert path.exists()
    assert path.read_bytes() == b"downloaded"
    assert calls and calls[0][0].endswith("hand_landmarker.task")


def test_ensure_model_raises_if_download_produces_nothing(tmp_path):
    def noop_download(url, dest):
        pass  # writes nothing

    with pytest.raises(RuntimeError):
        ensure_model(models_dir=tmp_path, downloader=noop_download)
