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
