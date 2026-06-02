import math

import numpy as np
import pytest

from kalman_benchmark import (
    compute_metrics,
    generate_synthetic_sequence,
    run_filters,
)


def test_synthetic_sequence_and_filters_have_matching_shapes():
    sequence = generate_synthetic_sequence(samples=90, seed=7)
    outputs = run_filters(sequence)
    repeat = generate_synthetic_sequence(samples=90, seed=7)

    assert sequence.timestamps.shape == (90,)
    assert sequence.observed.shape == (90, 2)
    assert sequence.truth.shape == (90, 2)
    assert outputs.raw.shape == (90, 2)
    assert outputs.ema.shape == (90, 2)
    assert outputs.kalman.shape == (90, 2)
    assert np.array_equal(sequence.observed, repeat.observed)
    assert np.count_nonzero(sequence.still_mask) == 60
    assert np.count_nonzero(sequence.motion_mask) == 30
    assert not np.any(sequence.still_mask & sequence.motion_mask)
    assert sequence.truth[0].tolist() == pytest.approx([0.25, 0.45])
    assert sequence.truth[29].tolist() == pytest.approx([0.25, 0.45])
    assert sequence.truth[30].tolist() != pytest.approx([0.25, 0.45])
    assert sequence.truth[59].tolist() != pytest.approx([0.75, 0.55])
    assert sequence.truth[60].tolist() == pytest.approx([0.75, 0.55])


def test_kalman_reduces_still_segment_jitter_against_raw_points():
    sequence = generate_synthetic_sequence(samples=150, seed=11)
    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)

    assert metrics["raw"]["jitter_rms"] > 0
    assert metrics["kalman"]["jitter_rms"] < metrics["raw"]["jitter_rms"]
    assert math.isfinite(metrics["kalman"]["lag_rmse"])


def test_default_benchmark_shows_kalman_jitter_and_lag_improvement_over_ema():
    sequence = generate_synthetic_sequence()
    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)

    assert metrics["kalman"]["jitter_rms"] < metrics["ema"]["jitter_rms"]
    assert metrics["kalman"]["lag_rmse"] < metrics["ema"]["lag_rmse"]


def test_truth_backed_jitter_metric_uses_still_segment_position_error():
    sequence = generate_synthetic_sequence(samples=90, seed=4)
    shifted = sequence.truth.copy()
    shifted[sequence.still_mask] += 0.02
    outputs = run_filters(sequence)
    outputs = type(outputs)(raw=shifted, ema=outputs.ema, kalman=outputs.kalman)

    metrics = compute_metrics(sequence, outputs)

    assert metrics["raw"]["jitter_rms"] == pytest.approx((2 * (0.02**2)) ** 0.5)


def test_filters_reject_points_that_are_not_n_by_2():
    bad_points = np.array([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="shape"):
        from kalman_benchmark import ema_filter

        ema_filter(bad_points)

    with pytest.raises(ValueError, match="shape"):
        from kalman_benchmark import kalman_filter

        kalman_filter(bad_points, np.array([0.0, 0.1, 0.2]))


def test_metrics_reject_output_shape_mismatches():
    sequence = generate_synthetic_sequence(samples=90, seed=7)
    outputs = run_filters(sequence)
    bad_raw = np.zeros((90, 3))
    bad_outputs = type(outputs)(raw=bad_raw, ema=outputs.ema, kalman=outputs.kalman)

    with pytest.raises(ValueError, match="shape"):
        compute_metrics(sequence, bad_outputs)


def test_filters_reject_non_finite_points():
    from kalman_benchmark import ema_filter, kalman_filter

    points = np.array([[0.1, 0.2], [math.nan, 0.3]])

    with pytest.raises(ValueError, match="finite"):
        ema_filter(points)

    with pytest.raises(ValueError, match="finite"):
        kalman_filter(points, np.array([0.0, 0.1]))


def test_ema_filter_rejects_invalid_alpha():
    from kalman_benchmark import ema_filter

    points = np.array([[0.1, 0.2], [0.2, 0.3]])

    for alpha in (-0.1, 0.0, 1.1, math.nan):
        with pytest.raises(ValueError, match="alpha"):
            ema_filter(points, alpha=alpha)


def test_truthless_metrics_validate_output_lengths():
    from kalman_benchmark import FilterOutputs, SequenceData

    sequence = SequenceData(
        timestamps=np.array([0.0, 0.1]),
        observed=np.array([[0.1, 0.2], [0.2, 0.3]]),
        truth=None,
        still_mask=np.array([False, False]),
        motion_mask=np.array([True, True]),
    )
    outputs = FilterOutputs(
        raw=np.array([[0.1, 0.2]]),
        ema=np.array([[0.1, 0.2], [0.2, 0.3]]),
        kalman=np.array([[0.1, 0.2], [0.2, 0.3]]),
    )

    with pytest.raises(ValueError, match="length"):
        compute_metrics(sequence, outputs)


def test_load_sequence_reads_json_records(tmp_path):
    input_path = tmp_path / "sequence.json"
    input_path.write_text(
        """
[
  {"timestamp": 0.0, "x": 0.10, "y": 0.20},
  {"timestamp": 0.1, "x": 0.20, "y": 0.30}
]
""".strip(),
        encoding="utf-8",
    )

    from kalman_benchmark import load_sequence

    sequence = load_sequence(input_path)

    assert sequence.timestamps.tolist() == pytest.approx([0.0, 0.1])
    np.testing.assert_allclose(sequence.observed, [[0.10, 0.20], [0.20, 0.30]])
    assert sequence.truth is None


def test_load_sequence_reads_csv_records(tmp_path):
    input_path = tmp_path / "sequence.csv"
    input_path.write_text(
        "timestamp,x,y\n0.0,0.10,0.20\n0.1,0.20,0.30\n",
        encoding="utf-8",
    )

    from kalman_benchmark import load_sequence

    sequence = load_sequence(input_path)

    assert sequence.timestamps.tolist() == pytest.approx([0.0, 0.1])
    np.testing.assert_allclose(sequence.observed, [[0.10, 0.20], [0.20, 0.30]])
    assert sequence.truth is None
