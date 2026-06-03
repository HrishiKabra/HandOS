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


_CONTROL_DIRECTIVES = {
    "cursor_control": "cursor",
    "scroll_control": "scroll",
    "drag_start": "drag",
}


class ActionDispatcher:
    """Applies effect actions and `when` gating; returns a control directive for
    continuous-control actions. The engine owns per-hand control/drag state."""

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
        self._active_app = active_app
        self._shell_runner = shell_runner

    def dispatch(self, rule: GestureRule) -> str | None:
        if rule.when and rule.when.active_app is not None:
            if self._active_app() != rule.when.active_app:
                return None
        atype = rule.action.type
        if atype in _CONTROL_DIRECTIVES:
            return _CONTROL_DIRECTIVES[atype]
        params = rule.action.params
        if atype == "click":
            button = params.get("button", "left")
            self.hid.click(button, True)
            self.hid.click(button, False)
        elif atype == "key_combo":
            self.hid.key_combo(params["keys"])
        elif atype == "switch_mode":
            self.current_mode = params["target"]
        elif atype == "shell":
            self._shell_runner(params["command"])
        else:
            raise ValueError(f"unhandled action type: {atype}")
        return None


__all__ = ["ActionDispatcher"]
