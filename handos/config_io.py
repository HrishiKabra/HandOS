from __future__ import annotations

import shutil
from pathlib import Path

from .constants import default_config_path as _default_config_path


def default_config_path() -> Path:
    """Thin wrapper so tests can monkeypatch handos.config_io.default_config_path."""
    return _default_config_path()


def bundled_default_config_path() -> Path:
    """The default_gestures.yaml shipped in the repo/package."""
    return Path(__file__).parent.parent / "config" / "default_gestures.yaml"


def ensure_user_config(dest: Path | None = None) -> bool:
    """Copy the bundled default to the user config if it does not exist.

    Returns True if the file was created, False if it already existed."""
    target = Path(dest) if dest is not None else default_config_path()
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundled_default_config_path(), target)
    return True


__all__ = ["bundled_default_config_path", "ensure_user_config"]
