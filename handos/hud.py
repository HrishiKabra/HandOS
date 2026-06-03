from __future__ import annotations

import math
from typing import Any

import numpy as np


THUMBNAIL_MAX_WIDTH = 320
THUMBNAIL_MAX_HEIGHT = 180
HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


class HUDOverlay:
    """Small non-interactive status overlay for HandOS runtime state."""

    def __init__(self) -> None:
        self._tk: Any | None = None
        self._root: Any | None = None
        self._canvas: Any | None = None
        self._label: Any | None = None
        self._image: Any | None = None

    def start(self) -> None:
        if self._root is not None:
            return

        import tkinter as tk

        root = tk.Tk()
        root.title("HandOS")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.78)
        root.geometry("+24+24")
        root.configure(bg="#101820")

        canvas = tk.Canvas(
            root,
            width=THUMBNAIL_MAX_WIDTH,
            height=THUMBNAIL_MAX_HEIGHT,
            bg="#05070a",
            highlightthickness=0,
        )
        canvas.pack(padx=10, pady=(10, 0))

        label = tk.Label(
            root,
            justify="left",
            anchor="w",
            font=("Menlo", 12),
            fg="#f5f7fa",
            bg="#101820",
            padx=12,
            pady=10,
        )
        label.pack()

        self._tk = tk
        self._root = root
        self._canvas = canvas
        self._label = label
        self.update(mode="unknown", active=False, last_gesture=None, fps=0.0)

    def update(
        self,
        *,
        mode: str,
        active: bool,
        last_gesture: str | None,
        fps: float,
        frame: Any | None = None,
        landmarks: list[Any] | None = None,
    ) -> None:
        if self._root is None or self._label is None:
            return

        frame_status = "frame: none"
        if frame is not None and hasattr(frame, "shape"):
            height, width = frame.shape[:2]
            frame_status = f"frame: {width}x{height}"
            self._draw_frame(frame, landmarks)
        elif self._canvas is not None:
            self._canvas.delete("all")
            self._canvas.create_text(
                THUMBNAIL_MAX_WIDTH // 2,
                THUMBNAIL_MAX_HEIGHT // 2,
                text="no frame",
                fill="#8ea4b8",
                font=("Menlo", 12),
            )

        text = "\n".join(
            [
                f"mode: {mode}",
                f"active: {'yes' if active else 'no'}",
                f"last gesture: {last_gesture or '-'}",
                f"fps: {float(fps):.1f}",
                frame_status,
            ],
        )
        self._label.configure(text=text)
        self._root.update_idletasks()
        self._root.update()

    def stop(self) -> None:
        root = self._root
        self._root = None
        self._canvas = None
        self._label = None
        self._tk = None
        self._image = None
        if root is not None:
            root.destroy()

    def _draw_frame(self, frame: Any, landmarks: list[Any] | None) -> None:
        if self._tk is None or self._canvas is None:
            return

        ppm, width, height = _frame_to_ppm(
            frame,
            max_width=THUMBNAIL_MAX_WIDTH,
            max_height=THUMBNAIL_MAX_HEIGHT,
        )
        self._canvas.configure(width=width, height=height)
        image = self._tk.PhotoImage(data=ppm, format="PPM")
        self._image = image
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=image)

        if landmarks is None:
            return

        points = _landmark_canvas_points(landmarks, width=width, height=height)
        for start, end in HAND_CONNECTIONS:
            x1, y1 = points[start]
            x2, y2 = points[end]
            self._canvas.create_line(x1, y1, x2, y2, fill="#60d4f0", width=2)
        for x, y in points:
            radius = 3
            self._canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline="#101820",
                fill="#c8f060",
                width=1,
            )


def _frame_to_ppm(
    frame: Any,
    *,
    max_width: int = THUMBNAIL_MAX_WIDTH,
    max_height: int = THUMBNAIL_MAX_HEIGHT,
) -> tuple[bytes, int, int]:
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("frame must be an image array with at least three channels")

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("frame must have positive dimensions")
    if max_width <= 0 or max_height <= 0:
        raise ValueError("thumbnail bounds must be positive")

    scale = min(max_width / width, max_height / height, 1.0)
    next_width = max(1, int(round(width * scale)))
    next_height = max(1, int(round(height * scale)))
    y_indices = np.minimum(
        (np.arange(next_height) / scale).astype(int),
        height - 1,
    )
    x_indices = np.minimum(
        (np.arange(next_width) / scale).astype(int),
        width - 1,
    )
    thumbnail = image[y_indices][:, x_indices, :3]
    rgb = thumbnail[..., ::-1].astype(np.uint8, copy=False)
    header = f"P6\n{next_width} {next_height}\n255\n".encode("ascii")
    return header + rgb.tobytes(), next_width, next_height


def _landmark_canvas_points(
    landmarks: list[Any],
    *,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    if len(landmarks) != 21:
        raise ValueError("landmarks must contain 21 MediaPipe hand points")

    points: list[tuple[float, float]] = []
    for landmark in landmarks:
        if all(hasattr(landmark, attr) for attr in ("x", "y")):
            x = float(landmark.x)
            y = float(landmark.y)
        else:
            x = float(landmark[0])
            y = float(landmark[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("landmark coordinates must be finite")
        points.append((x * width, y * height))
    return points


__all__ = ["HUDOverlay"]
