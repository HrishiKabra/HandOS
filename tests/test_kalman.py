from __future__ import annotations

import numpy as np
import pytest

from handos.kalman import KalmanCV


def _circle(n=120, radius=0.3, center=(0.5, 0.5), revolutions=1.0):
    t = np.linspace(0.0, 2.0 * np.pi * revolutions, n)
    x = center[0] + radius * np.cos(t)
    y = center[1] + radius * np.sin(t)
    return np.stack([x, y], axis=1)


def _rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def test_cv_initializes_to_first_measurement():
    f = KalmanCV()
    out = f.update((0.2, 0.7), dt=1 / 30)
    assert out == pytest.approx([0.2, 0.7], abs=1e-9)
    assert f.velocity == pytest.approx([0.0, 0.0], abs=1e-9)


def test_cv_reduces_noise_rmse_on_circle():
    truth = _circle()
    rng = np.random.default_rng(0)
    noisy = truth + rng.normal(0.0, 0.01, truth.shape)
    f = KalmanCV(process_noise=1.0, measurement_noise=0.01)
    filtered = np.array([f.update(tuple(p), dt=1 / 30) for p in noisy])
    assert _rmse(filtered[10:], truth[10:]) < _rmse(noisy[10:], truth[10:])


def test_cv_converges_within_10_frames():
    truth = _circle()
    rng = np.random.default_rng(1)
    noisy = truth + rng.normal(0.0, 0.01, truth.shape)
    f = KalmanCV(process_noise=1.0, measurement_noise=0.01)
    filtered = np.array([f.update(tuple(p), dt=1 / 30) for p in noisy])
    err = np.linalg.norm(filtered - truth, axis=1)
    assert err[10] < 0.03


def test_cv_predict_extrapolates_velocity():
    f = KalmanCV(process_noise=1.0, measurement_noise=0.001)
    for i in range(20):
        f.update((0.1 + 0.01 * i, 0.5), dt=1 / 30)
    nxt = f.predict(dt=1 / 30)
    assert nxt[0] > f.state[0] - 1e-9


from handos.kalman import KalmanCA


def _accel_trajectory(n=120, dt=1 / 30):
    t = np.arange(n) * dt
    x = 0.1 + 0.2 * t + 0.5 * 0.8 * t ** 2
    y = 0.1 + 0.1 * t + 0.5 * 0.6 * t ** 2
    return np.stack([x, y], axis=1)


def test_ca_initializes_to_first_measurement():
    f = KalmanCA()
    out = f.update((0.3, 0.4), dt=1 / 30)
    assert out == pytest.approx([0.3, 0.4], abs=1e-9)


def test_ca_outperforms_cv_on_acceleration():
    truth = _accel_trajectory()
    rng = np.random.default_rng(2)
    noisy = truth + rng.normal(0.0, 0.005, truth.shape)
    cv = KalmanCV(process_noise=1.0, measurement_noise=0.005)
    ca = KalmanCA(process_noise=1.0, measurement_noise=0.005)
    f_cv = np.array([cv.update(tuple(p), dt=1 / 30) for p in noisy])
    f_ca = np.array([ca.update(tuple(p), dt=1 / 30) for p in noisy])
    assert _rmse(f_ca[15:], truth[15:]) < _rmse(f_cv[15:], truth[15:])


from handos.kalman import AdaptiveKalman


def test_adaptive_starts_on_cv():
    f = AdaptiveKalman(velocity_threshold=0.35)
    f.update((0.5, 0.5), dt=1 / 30)
    assert f.active_model == "cv"


def test_adaptive_switches_to_ca_on_fast_motion():
    f = AdaptiveKalman(velocity_threshold=0.2, process_noise=1.0, measurement_noise=0.001)
    for i in range(10):
        f.update((0.1 + 0.1 * i, 0.5), dt=1 / 30)
    assert f.active_model == "ca"


def test_adaptive_migration_preserves_position():
    f = AdaptiveKalman(velocity_threshold=0.2, process_noise=1.0, measurement_noise=0.001)
    last = None
    for i in range(10):
        last = f.update((0.1 + 0.1 * i, 0.5), dt=1 / 30)
    assert last[0] == pytest.approx(1.0, abs=0.2)
    assert last[1] == pytest.approx(0.5, abs=0.05)


def test_update_rejects_nonpositive_and_nan_dt():
    f = KalmanCV()
    f.update((0.5, 0.5), dt=1 / 30)
    for bad in (0.0, -0.01, float("nan")):
        with pytest.raises(ValueError):
            f.update((0.5, 0.5), dt=bad)


def test_zero_noise_configuration_is_numerically_stable():
    # measurement_noise=0 means infinite trust; the R floor must keep S
    # non-singular over many frames without raising or producing NaNs.
    f = KalmanCV(process_noise=0.0, measurement_noise=0.0)
    out = None
    for i in range(200):
        out = f.update((0.1 + 0.001 * i, 0.5), dt=1 / 30)
    assert np.all(np.isfinite(out))
    assert np.all(np.isfinite(f.P))


def test_adaptive_returns_to_cv_after_deceleration_preserving_position():
    f = AdaptiveKalman(velocity_threshold=0.2, process_noise=1.0, measurement_noise=0.001)
    # Accelerate to force CA.
    for i in range(10):
        f.update((0.1 + 0.08 * i, 0.5), dt=1 / 30)
    assert f.active_model == "ca"
    # Hold still to bleed off velocity and force the CA->CV return path.
    last = None
    for _ in range(40):
        last = f.update((0.82, 0.5), dt=1 / 30)
    assert f.active_model == "cv"
    assert last[0] == pytest.approx(0.82, abs=0.05)
    assert last[1] == pytest.approx(0.5, abs=0.05)
