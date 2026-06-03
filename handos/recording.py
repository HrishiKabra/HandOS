from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_H5_SUFFIXES = (".h5", ".hdf5")


@dataclass
class Recording:
    timestamps: np.ndarray   # (N,)
    landmarks: np.ndarray    # (N, 21, 3); all-NaN row = no hand that frame
    labels: list[str]        # (N,)

    def __len__(self) -> int:
        return int(self.timestamps.shape[0])


def landmarks_to_array(landmarks) -> np.ndarray:
    """A frame's landmarks -> (21, 3); all-NaN when no hand is present."""
    if landmarks is None:
        return np.full((21, 3), np.nan)
    out = np.zeros((21, 3), dtype=float)
    for i, p in enumerate(landmarks):
        if hasattr(p, "x"):
            out[i] = [float(p.x), float(p.y), float(getattr(p, "z", 0.0))]
        else:
            out[i] = [float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0]
    return out


def save_recording(recording: Recording, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in _H5_SUFFIXES:
        _save_h5(recording, path)
    else:
        _save_npz(recording, path)
    return path


def load_recording(path) -> Recording:
    path = Path(path)
    if path.suffix.lower() in _H5_SUFFIXES:
        return _load_h5(path)
    return _load_npz(path)


def _save_npz(recording: Recording, path: Path) -> None:
    np.savez(
        path,
        timestamps=recording.timestamps,
        landmarks=recording.landmarks,
        labels=np.array(recording.labels, dtype=object),
    )


def _load_npz(path: Path) -> Recording:
    # np.savez appends .npz; honor the exact path the caller used.
    target = path if path.exists() else path.with_suffix(path.suffix + ".npz")
    data = np.load(target, allow_pickle=True)
    return Recording(
        timestamps=data["timestamps"],
        landmarks=data["landmarks"],
        labels=[str(x) for x in data["labels"].tolist()],
    )


def _save_h5(recording: Recording, path: Path) -> None:
    import h5py  # type: ignore[import-not-found]

    with h5py.File(path, "w") as f:
        f.create_dataset("timestamps", data=recording.timestamps)
        f.create_dataset("landmarks", data=recording.landmarks)
        f.create_dataset(
            "labels",
            data=np.array(recording.labels, dtype=h5py.string_dtype()),
        )


def _load_h5(path: Path) -> Recording:
    import h5py  # type: ignore[import-not-found]

    with h5py.File(path, "r") as f:
        labels = [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in f["labels"][()]
        ]
        return Recording(
            timestamps=f["timestamps"][()],
            landmarks=f["landmarks"][()],
            labels=labels,
        )


def record_session(
    pipeline,
    *,
    label: str = "",
    max_frames: int | None = None,
    max_seconds: float | None = None,
    now=time.perf_counter,
) -> Recording:
    pipeline.start()
    timestamps: list[float] = []
    frames: list[np.ndarray] = []
    labels: list[str] = []
    start = now()
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            if max_seconds is not None and now() - start >= max_seconds:
                break
            try:
                _img, landmarks, timestamp = pipeline.get_frame()
            except StopIteration:
                break
            timestamps.append(float(timestamp))
            frames.append(landmarks_to_array(landmarks))
            labels.append(label)
    finally:
        pipeline.stop()
    stacked = np.stack(frames) if frames else np.zeros((0, 21, 3))
    return Recording(np.array(timestamps, dtype=float), stacked, labels)


def replay_recording(recording: Recording, engine, on_snapshot=None) -> int:
    from .pipeline import HandFrame  # local import to avoid circular dependency

    count = 0
    for i in range(len(recording)):
        row = recording.landmarks[i]
        if np.isnan(row).all():
            hands = []
        else:
            # Convert stored (21, 3) array rows back to landmark objects
            lm = [type("P", (), {"x": float(row[j, 0]), "y": float(row[j, 1]), "z": float(row[j, 2])})()
                  for j in range(row.shape[0])]
            hands = [HandFrame("right", lm)]
        snapshot = engine.process(hands, float(recording.timestamps[i]))
        if on_snapshot is not None:
            on_snapshot(snapshot)
        count += 1
    return count


__all__ = [
    "Recording",
    "landmarks_to_array",
    "load_recording",
    "record_session",
    "replay_recording",
    "save_recording",
]
