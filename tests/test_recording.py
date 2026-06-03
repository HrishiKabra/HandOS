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
