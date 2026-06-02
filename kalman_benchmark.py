from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from handos.kalman import FingertipKalman

# Synthetic replay settings chosen for responsive tracking in the deterministic
# reference benchmark. These are not production cursor defaults or a guarantee
# that Kalman still-position RMSE beats raw noise for every seed/sample count.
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
    motion_count = final_start - first_end
    fractions = np.arange(1, motion_count + 1, dtype=float) / (motion_count + 1)
    truth[first_end:final_start] = start + fractions[:, np.newaxis] * (end - start)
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
    points = _validate_points("points", points)
    alpha = _validate_alpha(alpha)

    filtered = np.empty_like(points)
    filtered[0] = points[0]
    for index in range(1, len(points)):
        filtered[index] = alpha * points[index] + (1.0 - alpha) * filtered[index - 1]
    return filtered


def kalman_filter(points: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    points = _validate_points("points", points)
    timestamps = _validate_timestamps(timestamps, expected_length=len(points))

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
    observed = _validate_points("sequence.observed", sequence.observed)
    return FilterOutputs(
        raw=observed.copy(),
        ema=ema_filter(observed),
        kalman=kalman_filter(observed, sequence.timestamps),
    )


def compute_metrics(
    sequence: SequenceData,
    outputs: FilterOutputs,
) -> dict[str, dict[str, float]]:
    """Compute benchmark metrics for raw, EMA, and Kalman outputs.

    With truth data, ``jitter_rms`` is still-segment position RMSE and
    ``lag_rmse`` is motion-segment position RMSE. Without truth, ``jitter_rms``
    falls back to path smoothness and ``lag_rmse`` is NaN.
    """
    timestamps = _validate_timestamps(
        sequence.timestamps,
        expected_length=len(_validate_points("sequence.observed", sequence.observed)),
    )
    filters = {
        "raw": _validate_output_points("raw output", outputs.raw, len(timestamps)),
        "ema": _validate_output_points("ema output", outputs.ema, len(timestamps)),
        "kalman": _validate_output_points(
            "kalman output",
            outputs.kalman,
            len(timestamps),
        ),
    }
    if sequence.truth is None:
        return {
            name: {
                "jitter_rms": _path_smoothness(points),
                "lag_rmse": math.nan,
            }
            for name, points in filters.items()
        }

    truth = _validate_points("truth", sequence.truth)
    return {
        name: {
            "jitter_rms": _rms_error(points, truth, sequence.still_mask),
            "lag_rmse": _rms_error(points, truth, sequence.motion_mask),
        }
        for name, points in filters.items()
    }


def _rms_error(points: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    points = _validate_points("points", points)
    reference = _validate_points("reference", reference)
    if points.shape != reference.shape:
        raise ValueError(
            "points and reference must have matching shape; "
            f"got {points.shape} and {reference.shape}",
        )

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != len(points):
        raise ValueError(
            "mask must have shape (N,) matching points; "
            f"got {mask.shape} for points shape {points.shape}",
        )

    selected_points = points[mask]
    selected_reference = reference[mask]
    if len(selected_points) == 0:
        return math.nan

    diff = selected_points - selected_reference
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _path_smoothness(points: np.ndarray) -> float:
    points = _validate_points("points", points)
    if len(points) < 2:
        return math.nan

    deltas = np.diff(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))


def _validate_points(name: str, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,):
        raise ValueError(f"{name} must have shape (N, 2); got {points.shape}")
    if len(points) == 0:
        raise ValueError(f"{name} must have shape (N, 2) with N > 0")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain only finite values")
    return points


def _validate_output_points(
    name: str,
    points: np.ndarray,
    expected_length: int,
) -> np.ndarray:
    points = _validate_points(name, points)
    if len(points) != expected_length:
        raise ValueError(
            f"{name} length must match sequence length; "
            f"got {len(points)}, expected {expected_length}",
        )
    return points


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
        raise ValueError("alpha must be finite and satisfy 0 < alpha <= 1")
    return alpha


def _validate_timestamps(timestamps: np.ndarray, expected_length: int) -> np.ndarray:
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.ndim != 1 or len(timestamps) != expected_length:
        raise ValueError(
            "timestamps must be a 1D array matching points length; "
            f"got shape {timestamps.shape}, expected length {expected_length}",
        )
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps must contain only finite values")
    return timestamps
