from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from handos.kalman import KalmanCV

# Synthetic replay settings chosen for responsive tracking in the deterministic
# reference benchmark. These are not production cursor defaults or a guarantee
# that Kalman still-position RMSE beats raw noise for every seed/sample count.
BENCHMARK_PROCESS_NOISE = 5.0
BENCHMARK_MEASUREMENT_NOISE = 0.001
BENCHMARK_DEAD_ZONE_THRESHOLD = 0.001
BENCHMARK_EMA_ALPHA = 0.85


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


def load_sequence(path: str | Path) -> SequenceData:
    input_path = Path(path).expanduser()
    if not input_path.exists():
        raise ValueError(f"input file does not exist: {input_path}")
    if not input_path.is_file():
        raise ValueError(f"input path must be a file: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".json":
        records = _load_json_records(input_path)
    elif suffix == ".csv":
        records = _load_csv_records(input_path)
    else:
        raise ValueError("input file must be .json or .csv")

    if not records:
        raise ValueError("sequence must contain at least one record")

    normalized = [_normalize_record(record, index) for index, record in enumerate(records)]
    timestamps = _validate_timestamps(
        np.array([row[0] for row in normalized], dtype=float),
        expected_length=len(normalized),
    )
    if len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("timestamps must be strictly increasing")

    observed = _validate_points(
        "observed",
        np.array([[row[1], row[2]] for row in normalized], dtype=float),
    )
    count = len(timestamps)
    return SequenceData(
        timestamps=timestamps,
        observed=observed,
        truth=None,
        still_mask=np.zeros(count, dtype=bool),
        motion_mask=np.ones(count, dtype=bool),
    )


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


def ema_filter(points: np.ndarray, alpha: float = BENCHMARK_EMA_ALPHA) -> np.ndarray:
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

    kalman = KalmanCV(
        process_noise=BENCHMARK_PROCESS_NOISE,
        measurement_noise=BENCHMARK_MEASUREMENT_NOISE,
    )
    estimates = np.empty_like(points)
    prev_ts: float | None = None
    dt_default = 1.0 / 30.0
    for index, (point, timestamp) in enumerate(zip(points, timestamps, strict=True)):
        ts = float(timestamp)
        dt = dt_default if prev_ts is None else max(ts - prev_ts, 1e-6)
        prev_ts = ts
        estimates[index] = kalman.update((point[0], point[1]), dt=dt)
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


def print_metrics(metrics: dict[str, dict[str, float]]) -> None:
    print("filter      jitter_rms    lag_rmse")
    print("----------  ----------    --------")
    for name in ("raw", "ema", "kalman"):
        row = metrics[name]
        print(
            f"{name:<10}  "
            f"{_format_metric(row['jitter_rms']):>10}    "
            f"{_format_metric(row['lag_rmse']):>8}",
        )


def plot_results(
    sequence: SequenceData,
    outputs: FilterOutputs,
    output_path: str | Path | None = None,
    show: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 5))

    if sequence.truth is not None:
        truth = _validate_points("truth", sequence.truth)
        axis.plot(truth[:, 0], truth[:, 1], label="truth", linewidth=2.0)

    raw = _validate_output_points("raw output", outputs.raw, len(sequence.timestamps))
    ema = _validate_output_points("ema output", outputs.ema, len(sequence.timestamps))
    kalman = _validate_output_points(
        "kalman output",
        outputs.kalman,
        len(sequence.timestamps),
    )
    axis.plot(raw[:, 0], raw[:, 1], label="raw", alpha=0.5, linewidth=1.0)
    axis.plot(ema[:, 0], ema[:, 1], label="ema", linewidth=1.5)
    axis.plot(kalman[:, 0], kalman[:, 1], label="kalman", linewidth=1.5)

    axis.set_title("HandOS Kalman benchmark")
    axis.set_xlabel("x (normalized)")
    axis.set_ylabel("y (normalized)")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.invert_yaxis()
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()

    if output_path is not None:
        save_path = Path(output_path).expanduser()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)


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


def _load_json_records(path: Path) -> list[object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"input file must contain valid JSON: {path}") from exc
    if not isinstance(data, list):
        raise ValueError("JSON input must be a list of records")
    return data


def _load_csv_records(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _normalize_record(record: object, index: int) -> tuple[float, float, float]:
    if not isinstance(record, dict):
        raise ValueError(f"record {index} must be an object")

    values = []
    for field in ("timestamp", "x", "y"):
        raw_value = record.get(field)
        if raw_value is None:
            raise ValueError(f"record {index} missing required field {field!r}")
        try:
            values.append(float(raw_value))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"record {index} field {field!r} must be numeric",
            ) from exc
    return (values[0], values[1], values[2])


def _format_metric(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return "n/a"
    return f"{value:.6f}"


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the HandOS Kalman benchmark.")
    parser.add_argument("--input", type=Path, help="JSON or CSV sequence to replay.")
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Optional plot output path.")
    parser.add_argument("--no-show", action="store_true", help="Do not show the plot.")
    args = parser.parse_args(argv)

    if args.input is not None:
        sequence = load_sequence(args.input)
    else:
        sequence = generate_synthetic_sequence(samples=args.samples, seed=args.seed)

    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)
    print_metrics(metrics)
    if args.output is not None or not args.no_show:
        plot_results(sequence, outputs, output_path=args.output, show=not args.no_show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
