from __future__ import annotations

import time
from typing import Any

import numpy as np

from .constants import DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH


class PipelineError(RuntimeError):
    """Raised when the camera or hand-tracking pipeline cannot continue."""


class HandPipeline:
    def __init__(self, camera_index: int = 0, target_fps: int = 30) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.camera_index = int(camera_index)
        self.target_fps = int(target_fps)
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._hands: Any | None = None

    def start(self) -> None:
        if self._capture is not None:
            return

        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineError(
                "OpenCV is unavailable; install opencv-python to use the camera pipeline",
            ) from exc

        try:
            import mediapipe as mp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineError(
                "MediaPipe is unavailable; install mediapipe to use hand tracking",
            ) from exc

        try:
            capture = cv2.VideoCapture(self.camera_index)
        except Exception as exc:
            raise PipelineError(f"could not open camera index {self.camera_index}") from exc
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise PipelineError(f"could not open camera index {self.camera_index}")

        self._configure_capture(cv2, capture)
        try:
            hands = self._create_hands(mp)
        except Exception as exc:
            capture.release()
            raise PipelineError(f"could not initialize MediaPipe Hands: {exc}") from exc

        self._cv2 = cv2
        self._capture = capture
        self._hands = hands

    def stop(self) -> None:
        capture = self._capture
        hands = self._hands
        self._capture = None
        self._hands = None
        self._cv2 = None

        if capture is not None:
            capture.release()
        if hands is not None and hasattr(hands, "close"):
            hands.close()

    def get_frame(self) -> tuple[np.ndarray, list[Any] | None, float]:
        if self._capture is None or self._hands is None or self._cv2 is None:
            raise PipelineError("camera pipeline has not been started")

        timestamp = time.perf_counter()
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise PipelineError("camera read failed")

        mirrored = self._cv2.flip(frame, 1)
        rgb = self._cv2.cvtColor(mirrored, self._cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        landmarks = self._extract_landmarks(results)
        return mirrored, landmarks, timestamp

    def _configure_capture(self, cv2: Any, capture: Any) -> None:
        settings = [
            ("CAP_PROP_FRAME_WIDTH", DEFAULT_CAMERA_WIDTH),
            ("CAP_PROP_FRAME_HEIGHT", DEFAULT_CAMERA_HEIGHT),
            ("CAP_PROP_FPS", self.target_fps),
        ]
        for property_name, value in settings:
            property_id = getattr(cv2, property_name, None)
            if property_id is None:
                continue
            try:
                capture.set(property_id, value)
            except Exception:
                # Some Linux camera backends expose a property but reject it.
                # HandOS can continue with the backend default in that case.
                continue

    @staticmethod
    def _create_hands(mp: Any) -> Any:
        try:
            hands_module = mp.solutions.hands
        except AttributeError:
            try:
                from mediapipe.python.solutions import hands as hands_module
            except Exception as exc:
                raise PipelineError(
                    "MediaPipe Hands API is unavailable; reinstall the official "
                    "mediapipe package",
                ) from exc

        return hands_module.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    @staticmethod
    def _extract_landmarks(results: Any) -> list[Any] | None:
        hands = getattr(results, "multi_hand_landmarks", None)
        if not hands:
            return None
        first_hand = hands[0]
        landmarks = getattr(first_hand, "landmark", None)
        if landmarks is None:
            return None
        return list(landmarks)


__all__ = ["HandPipeline", "PipelineError"]
