import math

import pytest

from kalman_benchmark import (
    compute_metrics,
    generate_synthetic_sequence,
    run_filters,
)


def test_synthetic_sequence_and_filters_have_matching_shapes():
    sequence = generate_synthetic_sequence(samples=90, seed=7)
    outputs = run_filters(sequence)

    assert sequence.timestamps.shape == (90,)
    assert sequence.observed.shape == (90, 2)
    assert sequence.truth.shape == (90, 2)
    assert outputs.raw.shape == (90, 2)
    assert outputs.ema.shape == (90, 2)
    assert outputs.kalman.shape == (90, 2)


def test_kalman_reduces_still_segment_jitter_against_raw_points():
    sequence = generate_synthetic_sequence(samples=150, seed=11)
    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)

    assert metrics["raw"]["jitter_rms"] > 0
    assert metrics["kalman"]["jitter_rms"] < metrics["raw"]["jitter_rms"]
    assert math.isfinite(metrics["kalman"]["lag_rmse"])


def test_truth_backed_jitter_metric_uses_still_segment_position_error():
    sequence = generate_synthetic_sequence(samples=90, seed=4)
    shifted = sequence.truth.copy()
    shifted[sequence.still_mask] += 0.02
    outputs = run_filters(sequence)
    outputs = type(outputs)(raw=shifted, ema=outputs.ema, kalman=outputs.kalman)

    metrics = compute_metrics(sequence, outputs)

    assert metrics["raw"]["jitter_rms"] == pytest.approx((2 * (0.02**2)) ** 0.5)
