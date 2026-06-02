from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from handos.kalman import FingertipKalman

BENCHMARK_PROCESS_NOISE = 5.0
BENCHMARK_MEASUREMENT_NOISE = 0.001
BENCHMARK_DEAD_ZONE_THRESHOLD = 0.001


@dataclass(frozen=True)
class SequenceData:
    timestamps: np.ndarray
    observed: np.ndarray
    truth: np.ndarray | None
    still_mask: np.ndarray
    motion_mask: np.ndarray


@dataclass(frozen=True)
class FilterOutputs:
    raw: np.ndarray
    ema: np.ndarray
    kalman: np.ndarray


def generate_synthetic_sequence(samples: int = 180, seed: int = 3) -> SequenceData:
    if samples < 30:
        raise ValueError("samples must be at least 30")

    rng = np.random.default_rng(seed)
    timestamps = np.arange(samples) / 30
    start = np.array([0.25, 0.45])
    end = np.array([0.75, 0.55])
    first_end = samples // 3
    final_start = (2 * samples) // 3

    truth = np.empty((samples, 2), dtype=float)
    truth[:first_end] = start
    truth[first_end:final_start] = np.linspace(
        start,
        end,
        final_start - first_end,
    )
    truth[final_start:] = end

    still_mask = np.zeros(samples, dtype=bool)
    still_mask[:first_end] = True
    still_mask[final_start:] = True
    motion_mask = ~still_mask

    noise = rng.normal(loc=0.0, scale=0.012, size=truth.shape)
    observed = np.clip(truth + noise, 0.0, 1.0)

    return SequenceData(
        timestamps=timestamps,
        observed=observed,
        truth=truth,
        still_mask=still_mask,
        motion_mask=motion_mask,
    )


def ema_filter(points: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        raise ValueError("points must not be empty")

    filtered = np.empty_like(points)
    filtered[0] = points[0]
    for index in range(1, len(points)):
        filtered[index] = alpha * points[index] + (1.0 - alpha) * filtered[index - 1]
    return filtered


def kalman_filter(points: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    if len(points) == 0:
        raise ValueError("points must not be empty")
    if len(points) != len(timestamps):
        raise ValueError("points and timestamps must have matching lengths")

    # Benchmark tuning intentionally favors responsiveness on the synthetic replay
    # so still-segment RMS error measures filtered tracking instead of settling lag.
    kalman = FingertipKalman(
        process_noise=BENCHMARK_PROCESS_NOISE,
        measurement_noise=BENCHMARK_MEASUREMENT_NOISE,
        dt=1 / 30,
        dead_zone_threshold=BENCHMARK_DEAD_ZONE_THRESHOLD,
    )
    estimates = np.empty_like(points)
    for index, (point, timestamp) in enumerate(zip(points, timestamps, strict=True)):
        estimates[index] = kalman.update(point[0], point[1], timestamp=float(timestamp))
    return estimates


def run_filters(sequence: SequenceData) -> FilterOutputs:
    return FilterOutputs(
        raw=np.asarray(sequence.observed, dtype=float).copy(),
        ema=ema_filter(sequence.observed),
        kalman=kalman_filter(sequence.observed, sequence.timestamps),
    )


def compute_metrics(
    sequence: SequenceData,
    outputs: FilterOutputs,
) -> dict[str, dict[str, float]]:
    filters = {
        "raw": outputs.raw,
        "ema": outputs.ema,
        "kalman": outputs.kalman,
    }
    if sequence.truth is None:
        return {
            name: {
                "jitter_rms": _path_smoothness(points),
                "lag_rmse": math.nan,
            }
            for name, points in filters.items()
        }

    return {
        name: {
            "jitter_rms": _rms_error(points, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(points, sequence.truth, sequence.motion_mask),
        }
        for name, points in filters.items()
    }


def _rms_error(points: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    selected_points = np.asarray(points, dtype=float)[mask]
    selected_reference = np.asarray(reference, dtype=float)[mask]
    if len(selected_points) == 0:
        return math.nan

    diff = selected_points - selected_reference
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _path_smoothness(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return math.nan

    deltas = np.diff(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))
