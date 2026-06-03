from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH
from .models import ensure_model


class PipelineError(RuntimeError):
    """Raised when the camera or hand-tracking pipeline cannot continue."""


@dataclass
class HandFrame:
    handedness: str          # "left" or "right" (user-frame, after mirror)
    landmarks: list[Any]     # 21 landmarks


def _normalize_handedness(label: str) -> str:
    # The frame is mirrored (selfie view), so MediaPipe's Left/Right are flipped
    # relative to the user's hands; swap them back.
    label = (label or "").lower()
    if label.startswith("l"):
        return "right"
    if label.startswith("r"):
        return "left"
    return label


def extract_hands(result: Any) -> list[HandFrame]:
    """Pull up to two hands (handedness + 21 landmarks) from a result."""
    hands = getattr(result, "hand_landmarks", None)
    handedness = getattr(result, "handedness", None)
    if not hands:
        return []
    out: list[HandFrame] = []
    for i, lm in enumerate(hands):
        label = "right"
        if handedness and i < len(handedness) and handedness[i]:
            label = _normalize_handedness(handedness[i][0].category_name)
        out.append(HandFrame(handedness=label, landmarks=list(lm)))
    return out


class HandLandmarkerPipeline:
    """Camera + MediaPipe Task API HandLandmarker. Up to two hands, VIDEO mode."""

    def __init__(self, camera_index: int = 0, target_fps: int = 30) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.camera_index = int(camera_index)
        self.target_fps = int(target_fps)
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._landmarker: Any | None = None
        self._mp: Any | None = None
        self._frame0: float | None = None
        self._last_ts_ms: int = -1

    def start(self) -> None:
        if self._capture is not None:
            return
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineError("OpenCV is unavailable; install opencv-python") from exc
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise PipelineError("MediaPipe Task API is unavailable") from exc

        capture = cv2.VideoCapture(self.camera_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise PipelineError(f"could not open camera index {self.camera_index}")
        self._configure_capture(cv2, capture)

        model_path = str(ensure_model())
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            running_mode=vision.RunningMode.VIDEO,
        )
        try:
            landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001
            capture.release()
            raise PipelineError(f"could not initialize HandLandmarker: {exc}") from exc

        self._cv2 = cv2
        self._mp = mp
        self._capture = capture
        self._landmarker = landmarker

    def stop(self) -> None:
        capture, landmarker = self._capture, self._landmarker
        self._capture = self._landmarker = self._cv2 = self._mp = None
        if capture is not None:
            capture.release()
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()

    def get_frame(self) -> tuple[np.ndarray, list[HandFrame], float]:
        if self._capture is None or self._landmarker is None or self._cv2 is None:
            raise PipelineError("pipeline has not been started")
        timestamp = time.perf_counter()
        if self._frame0 is None:
            self._frame0 = timestamp
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise PipelineError("camera read failed")
        mirrored = self._cv2.flip(frame, 1)
        rgb = self._cv2.cvtColor(mirrored, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(round((timestamp - self._frame0) * 1000.0), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        return mirrored, extract_hands(result), timestamp

    def _configure_capture(self, cv2: Any, capture: Any) -> None:
        for prop, value in (
            ("CAP_PROP_FRAME_WIDTH", DEFAULT_CAMERA_WIDTH),
            ("CAP_PROP_FRAME_HEIGHT", DEFAULT_CAMERA_HEIGHT),
            ("CAP_PROP_FPS", self.target_fps),
        ):
            prop_id = getattr(cv2, prop, None)
            if prop_id is None:
                continue
            try:
                capture.set(prop_id, value)
            except Exception:  # noqa: BLE001, S110
                continue


__all__ = ["HandLandmarkerPipeline", "PipelineError", "HandFrame", "extract_hands"]
