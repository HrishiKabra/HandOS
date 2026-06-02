from __future__ import annotations

from typing import Any


class HUDOverlay:
    """Small non-interactive status overlay for HandOS runtime state."""

    def __init__(self) -> None:
        self._tk: Any | None = None
        self._root: Any | None = None
        self._label: Any | None = None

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
    ) -> None:
        if self._root is None or self._label is None:
            return

        frame_status = "frame: none"
        if frame is not None and hasattr(frame, "shape"):
            height, width = frame.shape[:2]
            frame_status = f"frame: {width}x{height} skeleton"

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
        self._label = None
        self._tk = None
        if root is not None:
            root.destroy()


__all__ = ["HUDOverlay"]
