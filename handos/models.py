from __future__ import annotations

from pathlib import Path
from typing import Callable

from .constants import (
    HAND_LANDMARKER_FILENAME,
    HAND_LANDMARKER_URL,
    default_models_dir,
)


def _urlretrieve(url: str, dest: str) -> None:
    import urllib.request

    urllib.request.urlretrieve(url, dest)  # noqa: S310 (trusted Google host)


def ensure_model(
    *,
    models_dir: Path | None = None,
    url: str = HAND_LANDMARKER_URL,
    downloader: Callable[[str, str], None] = _urlretrieve,
) -> Path:
    """Return the cached hand_landmarker.task path, downloading it if absent."""
    directory = Path(models_dir) if models_dir is not None else default_models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / HAND_LANDMARKER_FILENAME
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(".task.part")
    downloader(url, str(tmp))
    if not tmp.exists() or tmp.stat().st_size == 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"model download produced no data from {url}")
    tmp.replace(target)
    return target


__all__ = ["ensure_model"]
