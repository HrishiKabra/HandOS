from __future__ import annotations

import subprocess
from typing import Callable

from ..constants import DEFAULT_RECOGNITION_MODE
from .nodes import GestureRule


def _frontmost_bundle_id() -> str | None:
    try:
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
    except ImportError:
        return None
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return None if app is None else str(app.bundleIdentifier())


def _default_shell_runner(command) -> None:
    if isinstance(command, str):
        subprocess.Popen(command, shell=True)
    else:
        subprocess.Popen(list(command))


class ActionDispatcher:
    """Applies when:/mode gating and drives the HID for a matched rule."""

    def __init__(
        self,
        hid,
        *,
        mode: str = DEFAULT_RECOGNITION_MODE,
        active_app: Callable[[], str | None] = _frontmost_bundle_id,
        shell_runner: Callable[[object], None] = _default_shell_runner,
    ) -> None:
        self.hid = hid
        self.current_mode = mode
        self.control: str | None = None
        self._active_app = active_app
        self._shell_runner = shell_runner

    def dispatch(self, rule: GestureRule) -> bool:
        if rule.when and rule.when.active_app is not None:
            if self._active_app() != rule.when.active_app:
                return False
        self._apply(rule.action.type, rule.action.params)
        return True

    def _apply(self, atype: str, params: dict) -> None:
        if atype == "cursor_control":
            self.control = "cursor"
        elif atype == "scroll_control":
            self.control = "scroll"
        elif atype == "click":
            button = params.get("button", "left")
            self.hid.click(button, True)
            self.hid.click(button, False)
        elif atype == "drag_start":
            self.control = "drag"
            self.hid.click(params.get("button", "left"), True)
        elif atype == "key_combo":
            self.hid.key_combo(params["keys"])
        elif atype == "switch_mode":
            self.current_mode = params["target"]
            self.control = None
        elif atype == "shell":
            self._shell_runner(params["command"])
        else:
            raise ValueError(f"unhandled action type: {atype}")
