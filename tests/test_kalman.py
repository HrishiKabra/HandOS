import math

import pytest

from handos.kalman import FingertipKalman


@pytest.mark.parametrize(
    ("process_noise", "measurement_noise", "dt", "dead_zone_threshold", "message"),
    [
        (-0.01, 0.1, 1 / 30, 0.002, "process_noise"),
        (0.01, -0.1, 1 / 30, 0.002, "measurement_noise"),
        (0.01, 0.1, 0.0, 0.002, "dt"),
        (0.01, 0.1, math.inf, 0.002, "dt"),
        (0.01, 0.1, 1 / 30, -0.001, "dead_zone_threshold"),
    ],
)
def test_constructor_rejects_invalid_config(
    process_noise,
    measurement_noise,
    dt,
    dead_zone_threshold,
    message,
):
    with pytest.raises(ValueError, match=message):
        FingertipKalman(
            process_noise=process_noise,
            measurement_noise=measurement_noise,
            dt=dt,
            dead_zone_threshold=dead_zone_threshold,
        )


@pytest.mark.parametrize(("x", "y"), [(math.nan, 0.5), (0.5, math.inf)])
def test_update_rejects_non_finite_measurements(x, y):
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    with pytest.raises(ValueError, match="measurement"):
        kalman.update(x, y, timestamp=1.0)


def test_reset_returns_filter_to_uninitialized_state():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    assert not kalman.initialized
    assert kalman.predict() == pytest.approx((0.0, 0.0))

    kalman.update(0.4, 0.6, timestamp=10.0)
    assert kalman.initialized

    kalman.reset()

    assert not kalman.initialized
    assert kalman.current_dt == pytest.approx(1 / 30)
    assert kalman.measurement_noise_scale == pytest.approx(1.0)
    assert kalman.predict() == pytest.approx((0.0, 0.0))


def test_repeated_measurements_converge_to_observed_position():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.05,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    estimate = (0.0, 0.0)
    for frame in range(1, 45):
        estimate = kalman.update(0.72, 0.24, timestamp=frame / 30)

    assert estimate == pytest.approx((0.72, 0.24), abs=0.015)


def test_update_uses_real_timestamp_delta():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    kalman.update(0.2, 0.3, timestamp=10.0)
    kalman.update(0.3, 0.4, timestamp=10.125)

    assert kalman.current_dt == pytest.approx(0.125)


def test_non_monotonic_timestamp_is_rejected():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)
    kalman.update(0.2, 0.3, timestamp=10.0)

    with pytest.raises(ValueError, match="timestamp"):
        kalman.update(0.3, 0.4, timestamp=10.0)


def test_filter_does_not_snap_directly_to_noisy_measurement():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.5,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    estimate = kalman.update(0.80, 0.50, timestamp=1 / 30)

    assert 0.50 < estimate[0] < 0.80
    assert estimate[1] == pytest.approx(0.50)


def test_zero_noise_configuration_remains_numerically_stable():
    kalman = FingertipKalman(
        process_noise=0.0,
        measurement_noise=0.0,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    estimate = (0.0, 0.0)
    for frame in range(8):
        estimate = kalman.update(0.5, 0.5, timestamp=frame / 30)

    assert estimate == pytest.approx((0.5, 0.5))


def test_update_returns_one_frame_prediction():
    kalman = FingertipKalman(
        process_noise=0.05,
        measurement_noise=0.01,
        dt=0.1,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.10, 0.50, timestamp=0.0)
    kalman.update(0.20, 0.50, timestamp=0.1)
    kalman.update(0.30, 0.50, timestamp=0.2)
    predicted = kalman.update(0.40, 0.50, timestamp=0.3)

    assert predicted[0] > 0.40
    assert predicted[1] == pytest.approx(0.50, abs=0.03)
    assert kalman.predict() == pytest.approx(predicted)


def test_initial_velocity_uncertainty_allows_prediction_under_adaptive_noise():
    kalman = FingertipKalman(
        process_noise=0.05,
        measurement_noise=0.01,
        dt=0.1,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.10, 0.50, timestamp=0.0)
    kalman.update(0.20, 0.50, timestamp=0.1)
    kalman.update(0.30, 0.50, timestamp=0.2)
    predicted = kalman.update(0.40, 0.50, timestamp=0.3)

    assert predicted[0] > 0.40
    assert kalman.measurement_noise_scale == pytest.approx(8.0)


def test_dead_zone_zeroes_small_velocity_and_locks_prediction():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.1,
        dt=0.1,
        dead_zone_threshold=10.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    predicted = kalman.update(0.501, 0.5005, timestamp=0.1)

    assert kalman.velocity == pytest.approx((0.0, 0.0))
    assert kalman.predict() == pytest.approx(predicted)


def test_adaptive_measurement_noise_changes_with_innovation_size():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.1,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    kalman.update(0.502, 0.501, timestamp=1 / 30)
    small_innovation_scale = kalman.measurement_noise_scale

    kalman.update(0.90, 0.10, timestamp=2 / 30)
    large_innovation_scale = kalman.measurement_noise_scale

    assert small_innovation_scale < 1.0
    assert large_innovation_scale > 1.0
    assert large_innovation_scale > small_innovation_scale


def test_adaptive_measurement_noise_scale_is_bounded():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    assert kalman._adaptive_measurement_noise_scale(0.0) == pytest.approx(0.5)
    assert kalman._adaptive_measurement_noise_scale(0.01) == pytest.approx(0.5)
    assert kalman._adaptive_measurement_noise_scale(0.08) == pytest.approx(8.0)
    assert kalman._adaptive_measurement_noise_scale(1.0) == pytest.approx(8.0)
    assert kalman._adaptive_measurement_noise_scale(0.045) == pytest.approx(4.25)
