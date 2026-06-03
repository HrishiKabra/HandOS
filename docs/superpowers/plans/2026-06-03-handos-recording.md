# HandOS Recording Implementation Plan (Phase 2, Plan D)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Capture raw landmarks + timestamps to disk (`handos record`) and replay them through the engine without a webcam (`handos replay`). This is both a debug tool and the training-data source for the Phase 3 classifier.

**Architecture:** A `Recording` is `(timestamps[N], landmarks[N,21,3], labels[N])`; a missing hand is an all-NaN landmark row. Save/load picks a backend by file extension — `.hdf5`/`.h5` → h5py (on-device), anything else (`.npz`) → NumPy. `record_session(pipeline, ...)` pulls frames into a `Recording`; `replay_recording(recording, engine, ...)` feeds each frame to `engine.process`. The record/replay logic and the `.npz` backend are fully unit-tested with NumPy; the h5py backend and live capture are validated on-device.

**Key insight:** a `(21,3)` NumPy row works directly as `landmarks` for the engine — the recognizer/cursor read `p[0]/p[1]` when `p.x` is absent — so replay needs no landmark-object reconstruction.

**Tech Stack:** NumPy, h5py (on-device), Click, the Phase 1 pipeline + engine.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase2-observability-design.md` (Plan D).

**Not headless-testable (validated on-device):** the h5py backend (h5py absent here — its test is `importorskip`-guarded) and live camera capture in `record`. Everything else is unit-tested.

---

## File structure (this plan)

- Create: `handos/recording.py` — `Recording`, `save_recording`, `load_recording`, `record_session`, `replay_recording`, `landmarks_to_array`
- Modify: `handos/main.py` — `record` and `replay` commands
- Modify: `pyproject.toml` — add `h5py` dependency
- Tests: `tests/test_recording.py`

Gate: this plan's test files plus the full suite green.

---

## Task 1: Recording model + save/load backends

**Files:** Create `handos/recording.py`, `tests/test_recording.py`; modify `pyproject.toml`

- [ ] **Step 1: Write the failing test**

Create `tests/test_recording.py`:

```python
from __future__ import annotations

import numpy as np
import pytest

from handos.recording import Recording, load_recording, save_recording


def _recording(n=5):
    ts = np.arange(n, dtype=float) / 30.0
    lm = np.zeros((n, 21, 3), dtype=float)
    for i in range(n):
        lm[i, 8] = [0.1 * i, 0.2, 0.0]
    lm[2, :, :] = np.nan  # frame 2 = no hand
    labels = ["POINT"] * n
    return Recording(timestamps=ts, landmarks=lm, labels=labels)


def test_npz_round_trip(tmp_path):
    rec = _recording()
    path = tmp_path / "session.npz"
    save_recording(rec, path)
    loaded = load_recording(path)
    assert np.allclose(loaded.timestamps, rec.timestamps)
    assert np.allclose(loaded.landmarks, rec.landmarks, equal_nan=True)
    assert list(loaded.labels) == rec.labels


def test_recording_len_and_shape():
    rec = _recording(7)
    assert len(rec) == 7
    assert rec.landmarks.shape == (7, 21, 3)


def test_hdf5_round_trip(tmp_path):
    pytest.importorskip("h5py")  # validated on-device; skipped if h5py absent
    rec = _recording()
    path = tmp_path / "session.hdf5"
    save_recording(rec, path)
    loaded = load_recording(path)
    assert np.allclose(loaded.landmarks, rec.landmarks, equal_nan=True)
    assert list(loaded.labels) == rec.labels
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_recording.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/recording.py`:

```python
from __future__ import annotations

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


__all__ = [
    "Recording",
    "landmarks_to_array",
    "load_recording",
    "save_recording",
]
```

Add `"h5py>=3.0"` to `dependencies` in `pyproject.toml`.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_recording.py -q` → PASS (`test_hdf5_round_trip` SKIPS without h5py; the other 2 pass).

- [ ] **Step 5: Commit**

```bash
git add handos/recording.py pyproject.toml tests/test_recording.py
git commit -m "feat: add recording model with npz and hdf5 backends"
```

---

## Task 2: record_session + replay_recording orchestration

**Files:** Modify `handos/recording.py`; Test `tests/test_recording.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_recording.py`:

```python
from handos.recording import record_session, replay_recording


class _FakePipeline:
    def __init__(self, frames):
        self._frames = list(frames)
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def get_frame(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)


def test_record_session_collects_frames():
    # frame = (image, landmarks_or_None, timestamp)
    lm = [type("P", (), {"x": 0.1, "y": 0.2, "z": 0.0})() for _ in range(21)]
    frames = [(None, lm, 0.0), (None, None, 0.05), (None, lm, 0.1)]
    pipeline = _FakePipeline(frames)
    rec = record_session(pipeline, label="POINT")
    assert pipeline.started and pipeline.stopped
    assert len(rec) == 3
    assert np.isnan(rec.landmarks[1]).all()      # frame with no hand
    assert rec.labels == ["POINT", "POINT", "POINT"]


def test_replay_feeds_engine():
    rec = _recording(4)
    seen = []

    class _Engine:
        def process(self, landmarks, ts):
            seen.append((landmarks is None, ts))
            return object()

    replay_recording(rec, _Engine(), on_snapshot=lambda s: None)
    assert len(seen) == 4
    assert seen[2][0] is True   # frame 2 was all-NaN -> replayed as None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_recording.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Append to `handos/recording.py` (add `import time` at the top):

```python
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
    count = 0
    for i in range(len(recording)):
        row = recording.landmarks[i]
        landmarks = None if np.isnan(row).all() else row
        snapshot = engine.process(landmarks, float(recording.timestamps[i]))
        if on_snapshot is not None:
            on_snapshot(snapshot)
        count += 1
    return count
```

Add `record_session` and `replay_recording` to `__all__`.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_recording.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add handos/recording.py tests/test_recording.py
git commit -m "feat: add record and replay orchestration"
```

---

## Task 3: `handos record` and `handos replay` commands

**Files:** Modify `handos/main.py`; Test `tests/test_recording.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_recording.py`:

```python
from click.testing import CliRunner


def test_replay_command_summarizes(tmp_path, monkeypatch):
    from handos.main import main

    rec = _recording(6)
    path = tmp_path / "session.npz"
    save_recording(rec, path)

    result = CliRunner().invoke(main, ["replay", "--input", str(path)])
    assert result.exit_code == 0
    assert "6" in result.output           # frame count reported
    assert "replay" in result.output.lower()
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_recording.py -k replay_command -q` → FAIL.

- [ ] **Step 3: Implement the commands**

In `handos/main.py`, add both commands (after `check`). `record` uses the live
pipeline (on-device); `replay` builds a dry-run engine so it never injects real
HID:

```python
@main.command()
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--label", default="", help="Gesture label to tag the samples.")
@click.option("--seconds", type=float, default=10.0, show_default=True)
@click.option("--camera-index", type=int, default=0, show_default=True)
def record(output, label, seconds, camera_index):
    """Record landmarks + timestamps from the camera to a recording file."""
    from .pipeline import HandLandmarkerPipeline, PipelineError
    from .recording import record_session, save_recording

    pipeline = HandLandmarkerPipeline(camera_index=camera_index, target_fps=DEFAULT_TARGET_FPS)
    try:
        rec = record_session(pipeline, label=label, max_seconds=seconds)
    except PipelineError as exc:
        raise click.ClickException(str(exc)) from exc
    saved = save_recording(rec, output)
    click.echo(f"Recorded {len(rec)} frames to {saved}")


@main.command()
@click.option("--input", "input_path", type=click.Path(path_type=Path), required=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path))
def replay(input_path, config_path):
    """Replay a recording through the engine (dry-run, no real HID)."""
    from .recording import load_recording, replay_recording

    rec = load_recording(input_path)
    config = _load_config(_resolve_config_path(config_path))
    engine, _hid = build_engine(config, dry_run=True)
    actions: list[str] = []

    def on_snap(snap):
        if snap.last_action:
            actions.append(snap.last_action)

    n = replay_recording(rec, engine, on_snapshot=on_snap)
    click.echo(f"Replayed {n} frames; {len(set(actions))} distinct actions fired.")
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_recording.py -q` → PASS.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add handos/main.py tests/test_recording.py
git commit -m "feat: add record and replay cli commands"
```

---

## Done criteria (Plan D)

- [ ] `Recording` round-trips through `.npz` (tested) and `.hdf5` (tested when h5py present); missing-hand frames are all-NaN rows.
- [ ] `record_session` collects frames from a pipeline (fake-pipeline tested); `replay_recording` feeds each frame to the engine, mapping NaN rows to `None`.
- [ ] `handos record` captures to a file; `handos replay` re-runs a recording through a dry-run engine and summarizes.
- [ ] Full suite green.

## On-device validation & Phase 3 bridge
- `handos record --output point.hdf5 --label POINT --seconds 5` → wave/hold the gesture; writes an HDF5 file.
- `handos replay --input point.hdf5` → re-runs recognition, reports frames + actions (no cursor movement).
- These HDF5 files are the training data for the Phase 3 classifier (`63-dim landmarks → 10 classes`, ONNX export, onnxruntime Core ML inference).
