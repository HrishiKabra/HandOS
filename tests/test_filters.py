from __future__ import annotations

import numpy as np

from handos.filters import OneEuroFilter


def test_first_sample_passes_through():
    f = OneEuroFilter()
    assert f.filter(0.5, dt=1 / 30) == 0.5


def test_reduces_jitter_on_static_signal():
    rng = np.random.default_rng(0)
    noisy = 0.5 + rng.normal(0, 0.02, 200)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    out = np.array([f.filter(float(x), dt=1 / 30) for x in noisy])
    # Filtered signal is far less jittery than the raw noise (after warmup).
    assert np.std(out[20:]) < np.std(noisy[20:]) * 0.6


def test_tracks_a_ramp_without_large_lag():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    out = None
    for i in range(60):
        out = f.filter(0.1 + 0.01 * i, dt=1 / 30)
    # After a steady ramp the output is close to the latest input (~0.69).
    assert abs(out - 0.69) < 0.05


def test_reset_clears_state():
    f = OneEuroFilter()
    f.filter(0.2, dt=1 / 30)
    f.reset()
    assert f.filter(0.9, dt=1 / 30) == 0.9
