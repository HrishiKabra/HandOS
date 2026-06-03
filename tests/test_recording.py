from __future__ import annotations

import numpy as np
import pytest

from handos.recording import Recording, load_recording, save_recording


def _recording(n=5):
    ts = np.arange(n, dtype=float) / 30.0
    lm = np.zeros((n, 21, 3), dtype=float)
    for i in range(n):
        lm[i, 8] = [0.1 * i, 0.2, 0.0]
    lm[2, :, :] = np.nan  # frame 2 = no hand
    labels = ["POINT"] * n
    return Recording(timestamps=ts, landmarks=lm, labels=labels)


def test_npz_round_trip(tmp_path):
    rec = _recording()
    path = tmp_path / "session.npz"
    save_recording(rec, path)
    loaded = load_recording(path)
    assert np.allclose(loaded.timestamps, rec.timestamps)
    assert np.allclose(loaded.landmarks, rec.landmarks, equal_nan=True)
    assert list(loaded.labels) == rec.labels


def test_recording_len_and_shape():
    rec = _recording(7)
    assert len(rec) == 7
    assert rec.landmarks.shape == (7, 21, 3)


def test_hdf5_round_trip(tmp_path):
    pytest.importorskip("h5py")  # validated on-device; skipped if h5py absent
    rec = _recording()
    path = tmp_path / "session.hdf5"
    save_recording(rec, path)
    loaded = load_recording(path)
    assert np.allclose(loaded.landmarks, rec.landmarks, equal_nan=True)
    assert list(loaded.labels) == rec.labels


from handos.recording import record_session, replay_recording


class _FakePipeline:
    def __init__(self, frames):
        self._frames = list(frames)
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def get_frame(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)


def test_record_session_collects_frames():
    # frame = (image, landmarks_or_None, timestamp)
    lm = [type("P", (), {"x": 0.1, "y": 0.2, "z": 0.0})() for _ in range(21)]
    frames = [(None, lm, 0.0), (None, None, 0.05), (None, lm, 0.1)]
    pipeline = _FakePipeline(frames)
    rec = record_session(pipeline, label="POINT")
    assert pipeline.started and pipeline.stopped
    assert len(rec) == 3
    assert np.isnan(rec.landmarks[1]).all()      # frame with no hand
    assert rec.labels == ["POINT", "POINT", "POINT"]


def test_replay_feeds_engine():
    rec = _recording(4)
    seen = []

    class _Engine:
        def process(self, hands, ts):
            seen.append((len(hands) == 0, ts))
            return object()

    replay_recording(rec, _Engine(), on_snapshot=lambda s: None)
    assert len(seen) == 4
    assert seen[2][0] is True   # frame 2 was all-NaN -> replayed as empty hands list


from click.testing import CliRunner


def test_replay_command_summarizes(tmp_path, monkeypatch):
    from handos.main import main

    rec = _recording(6)
    path = tmp_path / "session.npz"
    save_recording(rec, path)

    result = CliRunner().invoke(main, ["replay", "--input", str(path)])
    assert result.exit_code == 0
    assert "6" in result.output           # frame count reported
    assert "replay" in result.output.lower()
