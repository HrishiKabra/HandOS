from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    CALIBRATION_SAMPLES_PER_TARGET,
    CALIBRATION_TARGET_MARGIN_RATIO,
    DEFAULT_SCREEN_SIZE,
    default_calibration_path,
)


class CalibrationError(RuntimeError):
    """Raised when calibration data cannot be loaded or computed."""


def calibration_path(path: str | Path | None = None) -> Path:
    if path is None:
        return default_calibration_path()
    return Path(path).expanduser()


def save_calibration(matrix: Any, path: str | Path | None = None) -> Path:
    output_path = calibration_path(path)
    calibration_matrix = _validate_matrix(matrix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "matrix": calibration_matrix.tolist(),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_calibration(path: str | Path | None = None) -> np.ndarray:
    input_path = calibration_path(path)
    if not input_path.exists():
        raise CalibrationError(f"calibration file does not exist: {input_path}")
    if not input_path.is_file():
        raise CalibrationError(f"calibration path must be a file: {input_path}")

    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"calibration file must contain valid JSON: {input_path}") from exc

    matrix = raw.get("matrix") if isinstance(raw, dict) else raw
    return _validate_matrix(matrix)


def compute_perspective_transform(camera_points: Any, screen_points: Any) -> np.ndarray:
    source = _validate_four_points(camera_points, "camera_points")
    destination = _validate_four_points(screen_points, "screen_points")

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return _compute_homography_dlt(source, destination)

    matrix = cv2.getPerspectiveTransform(
        source.astype(np.float32),
        destination.astype(np.float32),
    )
    return _validate_matrix(matrix)


def apply_transform(matrix: Any, point: Any) -> tuple[float, float]:
    transform = _validate_matrix(matrix)
    x, y = _validate_point(point, "point")
    homogeneous = transform @ np.array([x, y, 1.0], dtype=float)
    denominator = float(homogeneous[2])
    if not math.isfinite(denominator) or abs(denominator) < 1e-12:
        raise CalibrationError("perspective transform produced an invalid denominator")
    return (float(homogeneous[0] / denominator), float(homogeneous[1] / denominator))


def run_calibration(
    output: str | Path | None = None,
    *,
    camera_index: int = 0,
    target_fps: int = 30,
    screen_size: tuple[int, int] = DEFAULT_SCREEN_SIZE,
    samples_per_target: int = CALIBRATION_SAMPLES_PER_TARGET,
) -> Path:
    """Run a simple point-at-target calibration flow and save the transform."""

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CalibrationError(
            "OpenCV is required for interactive calibration; install opencv-python",
        ) from exc

    from .pipeline import HandPipeline, PipelineError

    if samples_per_target <= 0:
        raise CalibrationError("samples_per_target must be positive")

    screen_width, screen_height = _validate_screen_size(screen_size)
    screen_targets = _screen_targets(screen_width, screen_height)
    camera_points: list[tuple[float, float]] = []
    pipeline = HandPipeline(camera_index=camera_index, target_fps=target_fps)
    window_name = "HandOS calibration"

    try:
        pipeline.start()
        _configure_calibration_window(cv2, window_name, screen_width, screen_height)

        for target_index, target in enumerate(screen_targets, start=1):
            samples: list[tuple[float, float]] = []
            while len(samples) < samples_per_target:
                frame, landmarks, _timestamp = pipeline.get_frame()
                display = _draw_calibration_target(
                    cv2,
                    frame,
                    target,
                    (screen_width, screen_height),
                    target_index,
                    len(screen_targets),
                    len(samples),
                    samples_per_target,
                )
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    raise CalibrationError("calibration cancelled")
                if key != ord(" "):
                    continue
                if landmarks is None:
                    continue
                samples.append(_landmark_xy(landmarks[8]))

            camera_points.append(tuple(np.mean(np.asarray(samples, dtype=float), axis=0)))

    except PipelineError as exc:
        raise CalibrationError(str(exc)) from exc
    finally:
        pipeline.stop()
        try:
            cv2.destroyWindow(window_name)
        except Exception:
            pass

    matrix = compute_perspective_transform(camera_points, screen_targets)
    return save_calibration(matrix, output)


def _compute_homography_dlt(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    rows: list[list[float]] = []
    for (x, y), (u, v) in zip(source, destination, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])

    design = np.asarray(rows, dtype=float)
    try:
        _u, singular_values, vt = np.linalg.svd(design)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("could not compute perspective transform") from exc

    if singular_values[-1] == 0.0 and np.count_nonzero(singular_values < 1e-12) > 1:
        raise CalibrationError("calibration points are degenerate")

    matrix = vt[-1].reshape(3, 3)
    scale = matrix[2, 2]
    if abs(scale) < 1e-12:
        norm = np.linalg.norm(matrix)
        if norm < 1e-12:
            raise CalibrationError("calibration points are degenerate")
        matrix = matrix / norm
    else:
        matrix = matrix / scale
    return _validate_matrix(matrix)


def _validate_matrix(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.shape != (3, 3):
        raise CalibrationError(f"calibration matrix must have shape (3, 3); got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise CalibrationError("calibration matrix must contain only finite values")
    return values


def _validate_four_points(points: Any, name: str) -> np.ndarray:
    values = np.asarray(points, dtype=float)
    if values.shape != (4, 2):
        raise CalibrationError(f"{name} must contain exactly four 2D points")
    if not np.all(np.isfinite(values)):
        raise CalibrationError(f"{name} must contain only finite values")
    return values


def _validate_point(point: Any, name: str) -> tuple[float, float]:
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise CalibrationError(f"{name} must be a 2D point") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise CalibrationError(f"{name} must contain finite coordinates")
    return (x, y)


def _validate_screen_size(screen_size: tuple[int, int]) -> tuple[int, int]:
    width, height = screen_size
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise CalibrationError("screen_size must contain positive width and height")
    return (width, height)


def _screen_targets(width: int, height: int) -> list[tuple[float, float]]:
    margin_x = width * CALIBRATION_TARGET_MARGIN_RATIO
    margin_y = height * CALIBRATION_TARGET_MARGIN_RATIO
    return [
        (margin_x, margin_y),
        (width - margin_x, margin_y),
        (width - margin_x, height - margin_y),
        (margin_x, height - margin_y),
    ]


def _configure_calibration_window(
    cv2: Any,
    window_name: str,
    screen_width: int,
    screen_height: int,
) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.moveWindow(window_name, 0, 0)
    except Exception:
        pass
    cv2.resizeWindow(window_name, screen_width, screen_height)
    fullscreen_property = getattr(cv2, "WND_PROP_FULLSCREEN", None)
    fullscreen_value = getattr(cv2, "WINDOW_FULLSCREEN", None)
    if fullscreen_property is None or fullscreen_value is None:
        return
    try:
        cv2.setWindowProperty(window_name, fullscreen_property, fullscreen_value)
    except Exception:
        # Some OpenCV backends expose fullscreen constants but do not support
        # setting them. The window is still positioned and sized deterministically.
        pass


def _draw_calibration_target(
    cv2: Any,
    frame: np.ndarray,
    target: tuple[float, float],
    screen_size: tuple[int, int],
    target_index: int,
    target_count: int,
    sample_count: int,
    samples_per_target: int,
) -> np.ndarray:
    display = frame.copy()
    height, width = display.shape[:2]
    screen_width, screen_height = screen_size
    center = (
        int(target[0] / screen_width * width),
        int(target[1] / screen_height * height),
    )
    cv2.circle(display, center, 18, (0, 255, 255), 2)
    cv2.circle(display, center, 4, (0, 255, 255), -1)
    cv2.putText(
        display,
        (
            f"Target {target_index}/{target_count} "
            f"samples {sample_count}/{samples_per_target}; press Space"
        ),
        (24, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return display


def _landmark_xy(point: Any) -> tuple[float, float]:
    if all(hasattr(point, attr) for attr in ("x", "y")):
        return (float(point.x), float(point.y))
    return (float(point[0]), float(point[1]))


__all__ = [
    "CalibrationError",
    "apply_transform",
    "calibration_path",
    "compute_perspective_transform",
    "load_calibration",
    "run_calibration",
    "save_calibration",
]
