from __future__ import annotations

import numpy as np
import pytest

from handos.calibration import (
    CalibrationError,
    apply_affine,
    compute_affine,
    load_calibration,
    save_calibration,
)


def test_compute_affine_recovers_known_similarity():
    cam = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    screen = [(50 + 1000 * x, 20 + 1000 * y) for x, y in cam]
    m = compute_affine(cam, screen)
    assert m.shape == (2, 3)
    for (cx, cy), (sx, sy) in zip(cam, screen):
        ox, oy = apply_affine(m, (cx, cy))
        assert ox == pytest.approx(sx, abs=1e-3)
        assert oy == pytest.approx(sy, abs=1e-3)


def test_save_and_load_round_trip(tmp_path):
    m = np.array([[2.0, 0.0, 5.0], [0.0, 2.0, 7.0]])
    path = tmp_path / "calibration.json"
    save_calibration(m, path)
    loaded = load_calibration(path)
    assert np.allclose(loaded, m)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(CalibrationError):
        load_calibration(tmp_path / "nope.json")


def test_compute_affine_rejects_wrong_point_count():
    with pytest.raises(CalibrationError):
        compute_affine([(0.0, 0.0)], [(1.0, 1.0)])
