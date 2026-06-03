from __future__ import annotations

from abc import ABC, abstractmethod


class AbstractHID(ABC):
    """Interface for native input injection backends."""

    @abstractmethod
    def move(self, x: float, y: float, *, dragging: bool = False) -> None:
        """Move the cursor to absolute screen point (x, y) in logical points."""

    @abstractmethod
    def click(self, button: str, down: bool) -> None:
        """Press (down=True) or release (down=False) a mouse button."""

    @abstractmethod
    def scroll(self, dx: float, dy: float) -> None:
        """Emit one pixel-unit scroll event (dy>0 scrolls content up/away)."""

    @abstractmethod
    def key_combo(self, keys) -> None:
        """Press a chord of keys (modifiers + one key) then release them."""
