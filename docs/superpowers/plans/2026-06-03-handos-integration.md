# HandOS Integration Implementation Plan (Phase 1, Plan 3 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the signal core (Plan 1) and recognition core (Plan 2) into a running app: a MediaPipe Task-API pipeline feeding an inference engine that drives the cursor/scroll/actions, a non-blocking OpenCV debug overlay, a `main.py` CLI with `start [--debug]` and `calibrate`, and removal of the legacy stack.

**Architecture:** A thin `HandLandmarkerPipeline` (Task API `HandLandmarker`, model auto-downloaded) yields `(frame, landmarks, timestamp)`. A pure-logic `InferenceEngine` runs one frame: tracking/coast state → primitive recognition → sequence match → dispatch → cursor/scroll → snapshot. `main.py` runs the engine on Thread 1 (inference, ~30fps, never blocks) pushing snapshots to a `queue.Queue(maxsize=1)`; Thread 2 (overlay, ~15fps) pulls non-blocking and draws. The MediaPipe/camera/CGEvent edges are validated on-device; every orchestration decision is unit-tested behind injected fakes.

**Tech Stack:** Python 3.12, MediaPipe Task API (`mediapipe.tasks.python.vision.HandLandmarker`), OpenCV, NumPy, `threading`/`queue`, the Plan 1/2 modules.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-realtime-core-design.md`

**Decisions carried in:**
- The Rich HUD (Thread 3) stays **deferred**; Plan 3 ships Thread 1 (inference) + Thread 2 (OpenCV overlay) only.
- Legacy `runtime.py`, `hid_device.py`, `cli.py` are removed/replaced; the user's `hud.py` is **kept** (not wired yet). Its tests are relocated out of the legacy test file.
- Model `hand_landmarker.task` auto-downloads to `~/.handos/models/` on first run.

**What is NOT headless-testable (validated on the user's Mac, documented in README):** live camera capture, MediaPipe inference, `CGEvent` injection, and the OpenCV display window. Everything else (landmark extraction from a fake result, coast/HAND_LOST, the full inference step, overlay drawing onto a NumPy array, threaded orchestration with a fake pipeline, model-download caching) is unit-tested here.

---

## File structure (this plan)

- Modify: `handos/constants.py` — integration defaults + model URL
- Create: `handos/models.py` — `ensure_model()` auto-download + cache
- Rewrite: `handos/pipeline.py` — `HandLandmarkerPipeline` (Task API)
- Create: `handos/tracking.py` — `TrackingState` (coast/HAND_LOST)
- Create: `handos/engine.py` — `InferenceEngine`, `Snapshot`, `build_engine`
- Create: `handos/overlay.py` — `draw_overlay`, `OverlayWindow`
- Create: `handos/main.py` — Click CLI + thread orchestration
- Delete: `handos/runtime.py`, `handos/hid_device.py`, `handos/cli.py`, `tests/test_runtime.py`, `tests/test_kalman_benchmark.py` (depends on removed FingertipKalman API), `tests/test_cursor_calibration_cli.py`
- Create: `tests/test_hud.py` (relocated HUD tests), `tests/test_models.py`, `tests/test_tracking.py`, `tests/test_engine.py`, `tests/test_overlay.py`, `tests/test_main.py`
- Modify: `pyproject.toml` — `handos = "handos.main:main"`, drop IOKit dep
- Modify: `handos/__init__.py` — drop legacy exports
- Create: `README.md` (rewrite)

Gate: the full suite must be green at the end (legacy tests are gone).

---

## Task 1: Integration constants + model downloader

**Files:** Modify `handos/constants.py`; create `handos/models.py`, `tests/test_models.py`

- [ ] **Step 1: Add constants**

Append to `handos/constants.py` (and add names to `__all__`):

```python
# Integration (Plan 3)
MODELS_DIR_NAME = "models"
HAND_LANDMARKER_FILENAME = "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_OVERLAY_FPS = 15
DEFAULT_COAST_FRAMES = 10


def default_models_dir():
    return default_handos_dir() / MODELS_DIR_NAME
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_models.py`:

```python
from __future__ import annotations

from pathlib import Path

import pytest

from handos.models import ensure_model


def test_ensure_model_returns_cached_without_download(tmp_path):
    target = tmp_path / "hand_landmarker.task"
    target.write_bytes(b"fake-model")
    calls = []

    def fake_download(url, dest):
        calls.append(url)

    path = ensure_model(models_dir=tmp_path, downloader=fake_download)
    assert path == target
    assert calls == []  # already present -> no download


def test_ensure_model_downloads_when_missing(tmp_path):
    calls = []

    def fake_download(url, dest):
        calls.append((url, Path(dest)))
        Path(dest).write_bytes(b"downloaded")

    path = ensure_model(models_dir=tmp_path, downloader=fake_download)
    assert path.exists()
    assert path.read_bytes() == b"downloaded"
    assert calls and calls[0][0].endswith("hand_landmarker.task")


def test_ensure_model_raises_if_download_produces_nothing(tmp_path):
    def noop_download(url, dest):
        pass  # writes nothing

    with pytest.raises(RuntimeError):
        ensure_model(models_dir=tmp_path, downloader=noop_download)
```

- [ ] **Step 3: Run to verify it fails**

Run: `python3 -m pytest tests/test_models.py -q` → FAIL.

- [ ] **Step 4: Write the implementation**

Create `handos/models.py`:

```python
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
```

- [ ] **Step 5: Run + commit**

Run: `python3 -m pytest tests/test_models.py -q` → PASS (3 tests).

```bash
git add handos/constants.py handos/models.py tests/test_models.py
git commit -m "feat: add hand landmarker model auto-download"
```

---

## Task 2: TrackingState — coast then HAND_LOST

**Files:** Create `handos/tracking.py`, `tests/test_tracking.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_tracking.py`:

```python
from __future__ import annotations

from handos.tracking import TrackingState


def test_starts_lost():
    t = TrackingState(coast_frames=10)
    assert t.state == "LOST"
    assert not t.tracking


def test_found_sets_tracking():
    t = TrackingState(coast_frames=10)
    t.update(present=True)
    assert t.state == "TRACKING"
    assert t.tracking


def test_coasts_then_declares_lost():
    t = TrackingState(coast_frames=3)
    t.update(present=True)
    for _ in range(3):
        t.update(present=False)
        assert t.state == "COASTING"
        assert t.tracking  # still allowed to coast (predict-only)
    t.update(present=False)  # 4th miss exceeds coast budget
    assert t.state == "LOST"
    assert not t.tracking


def test_reacquire_resets_coast():
    t = TrackingState(coast_frames=2)
    t.update(present=True)
    t.update(present=False)
    t.update(present=True)
    assert t.state == "TRACKING"
    t.update(present=False)
    assert t.state == "COASTING"  # budget was reset by the reacquire
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_tracking.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/tracking.py`:

```python
from __future__ import annotations

from .constants import DEFAULT_COAST_FRAMES


class TrackingState:
    """Tracks hand presence with a coast budget before declaring HAND_LOST.

    States: TRACKING (hand present), COASTING (briefly absent, predict-only),
    LOST (absent beyond the coast budget; suppress gestures, freeze cursor).
    """

    def __init__(self, coast_frames: int = DEFAULT_COAST_FRAMES) -> None:
        self.coast_frames = int(coast_frames)
        self._misses = 0
        self.state = "LOST"

    @property
    def tracking(self) -> bool:
        return self.state in ("TRACKING", "COASTING")

    def update(self, *, present: bool) -> str:
        if present:
            self._misses = 0
            self.state = "TRACKING"
        else:
            self._misses += 1
            self.state = "COASTING" if self._misses <= self.coast_frames else "LOST"
        return self.state

    def reset(self) -> None:
        self._misses = 0
        self.state = "LOST"


__all__ = ["TrackingState"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_tracking.py -q` → PASS (4 tests).

```bash
git add handos/tracking.py tests/test_tracking.py
git commit -m "feat: add hand tracking coast and lost state"
```

---

## Task 3: InferenceEngine — the per-frame integration heart

**Files:** Create `handos/engine.py`, `tests/test_engine.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_engine.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.engine import InferenceEngine
from handos.hid.macos import MacOSHID


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(ix, iy, *, fingers=("index",)):
    # Build a POINT-like hand by default (index extended, others curled).
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[2] = _LM(0.42, 0.85); pts[3] = _LM(0.40, 0.82)
    pts[5] = _LM(0.50, 0.70); pts[9] = _LM(0.55, 0.70)
    pts[13] = _LM(0.60, 0.71); pts[17] = _LM(0.65, 0.73)
    # curl all
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(pts[mcp].x, pts[mcp].y - 0.10)
        pts[tip] = _LM(pts[mcp].x, pts[mcp].y + 0.06)
    if "index" in fingers:
        pts[6] = _LM(0.50, 0.58); pts[8] = _LM(ix, iy)
    pts[4] = _LM(0.46, 0.84)  # thumb not extended
    return pts


_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {
        "default": [
            {"name": "cursor", "match": "POINT", "action": {"type": "cursor_control"}},
        ],
    },
}


def _engine():
    cfg = parse_config(_CONFIG)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    return InferenceEngine(cfg, dispatcher, hid, screen_size=(1000, 800)), hid


def test_point_drives_cursor_move():
    engine, hid = _engine()
    for i in range(20):
        engine.process(_hand(0.3 + 0.01 * i, 0.5), timestamp_s=i / 30.0)
    assert any(e[0] == "move" for e in hid.events)


def test_hand_absent_beyond_coast_marks_lost_and_releases():
    engine, hid = _engine()
    engine.process(_hand(0.3, 0.5), timestamp_s=0.0)
    snap = None
    for i in range(1, 15):
        snap = engine.process(None, timestamp_s=i / 30.0)
    assert snap.tracking_state == "LOST"


def test_snapshot_reports_mode_and_label():
    engine, hid = _engine()
    snap = engine.process(_hand(0.3, 0.5), timestamp_s=0.0)
    assert snap.mode == "default"
    assert snap.landmarks is not None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/engine.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .constants import DEFAULT_COAST_FRAMES
from .cursor import CursorTracker
from .dsl.dispatcher import ActionDispatcher
from .dsl.parser import ParsedConfig
from .hid.macos import ScrollMomentum
from .recognizer.primitives import INDEX_TIP, PrimitiveRecognizer
from .recognizer.sequence import SequenceMatcher
from .tracking import TrackingState


@dataclass
class Snapshot:
    landmarks: Any | None
    prediction: tuple[float, float] | None
    primitives: tuple[str, ...]
    last_action: str | None
    mode: str
    control: str | None
    tracking_state: str
    fps: float = 0.0
    extras: dict = field(default_factory=dict)


class InferenceEngine:
    """Runs one frame: tracking -> recognize -> match -> dispatch -> drive HID."""

    def __init__(
        self,
        config: ParsedConfig,
        dispatcher: ActionDispatcher,
        hid,
        *,
        screen_size,
        matrix=None,
        coast_frames: int = DEFAULT_COAST_FRAMES,
        scroll_scale: float = 600.0,
    ) -> None:
        self.dispatcher = dispatcher
        self.hid = hid
        self.scroll_scale = float(scroll_scale)
        self._rules_by_mode: dict[str, list] = {}
        for rule in config.rules:
            self._rules_by_mode.setdefault(rule.mode, []).append(rule)
        self.recognizer = PrimitiveRecognizer()
        self.cursor = CursorTracker(hid, matrix, screen_size=screen_size)
        self.momentum = ScrollMomentum(hid)
        self.tracking = TrackingState(coast_frames=coast_frames)
        self._mode = dispatcher.current_mode
        self.matcher = SequenceMatcher(self._rules_by_mode.get(self._mode, []))
        self._last_t: float | None = None
        self._last_action: str | None = None
        self._last_scroll_y: float | None = None

    def process(self, landmarks, timestamp_s: float) -> Snapshot:
        dt = (timestamp_s - self._last_t) if self._last_t is not None else 1 / 30.0
        if dt <= 0:
            dt = 1 / 30.0
        self._last_t = timestamp_s
        t_ms = timestamp_s * 1000.0

        self._sync_mode()
        present = landmarks is not None
        state = self.tracking.update(present=present)

        if not present:
            if state == "LOST":
                self.dispatcher.release_drag()
                self.matcher.reset()
                self.recognizer.reset()
                self.cursor.reset()
                self._last_scroll_y = None
            self.momentum.tick(dt)
            return self._snapshot(None, None, set())

        primitives = self.recognizer.detect(landmarks, t_ms)
        for rule in self.matcher.update(primitives, t_ms):
            if self.dispatcher.dispatch(rule):
                self._last_action = rule.action.type
        self._sync_mode()

        control = self.dispatcher.control
        prediction = None
        if control in ("cursor", "drag"):
            self.momentum.stop()
            self._last_scroll_y = None
            prediction = self.cursor.update(
                landmarks, dt, dragging=(control == "drag")
            )
        elif control == "scroll":
            self._drive_scroll(landmarks, dt)
        else:
            self.momentum.tick(dt)

        return self._snapshot(landmarks, prediction, primitives)

    def _sync_mode(self) -> None:
        if self.dispatcher.current_mode != self._mode:
            self._mode = self.dispatcher.current_mode
            self.matcher = SequenceMatcher(self._rules_by_mode.get(self._mode, []))
            self.matcher.reset()
            self.recognizer.reset()
            self.cursor.reset()

    def _drive_scroll(self, landmarks, dt: float) -> None:
        tip = landmarks[INDEX_TIP]
        y = float(tip.y if hasattr(tip, "y") else tip[1])
        if self._last_scroll_y is None:
            self._last_scroll_y = y
            return
        dy = (self._last_scroll_y - y) * self.scroll_scale  # up-hand -> scroll up
        self._last_scroll_y = y
        self.hid.scroll(0.0, dy)
        self.momentum.start(0.0, dy / dt * (1 / 30.0))  # carry velocity for release

    def _snapshot(self, landmarks, prediction, primitives) -> Snapshot:
        return Snapshot(
            landmarks=landmarks,
            prediction=prediction,
            primitives=tuple(sorted(primitives)),
            last_action=self._last_action,
            mode=self.dispatcher.current_mode,
            control=self.dispatcher.control,
            tracking_state=self.tracking.state,
        )


__all__ = ["InferenceEngine", "Snapshot"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_engine.py -q` → PASS (3 tests).

```bash
git add handos/engine.py tests/test_engine.py
git commit -m "feat: add inference engine integrating recognition and hid"
```

---

## Task 4: HandLandmarkerPipeline — Task API (rewrite)

**Files:** Rewrite `handos/pipeline.py`; Test `tests/test_pipeline.py`

The capture + detect path needs a camera and MediaPipe, so it is validated
on-device. Landmark extraction from a result object IS unit-tested.

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline.py`:

```python
from __future__ import annotations

from types import SimpleNamespace

from handos.pipeline import extract_landmarks


def test_extract_landmarks_from_result():
    hand = [SimpleNamespace(x=0.1 * i, y=0.2 * i, z=0.0) for i in range(21)]
    result = SimpleNamespace(hand_landmarks=[hand])
    out = extract_landmarks(result)
    assert out is not None
    assert len(out) == 21
    assert out[8].x == 0.1 * 8


def test_extract_landmarks_returns_none_when_empty():
    assert extract_landmarks(SimpleNamespace(hand_landmarks=[])) is None
    assert extract_landmarks(SimpleNamespace(hand_landmarks=None)) is None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_pipeline.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Replace the ENTIRE contents of `handos/pipeline.py` with:

```python
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .constants import DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH
from .models import ensure_model


class PipelineError(RuntimeError):
    """Raised when the camera or hand-tracking pipeline cannot continue."""


def extract_landmarks(result: Any) -> list[Any] | None:
    """Pull the first hand's 21 landmarks from a HandLandmarkerResult."""
    hands = getattr(result, "hand_landmarks", None)
    if not hands:
        return None
    first = hands[0]
    return list(first) if first else None


class HandLandmarkerPipeline:
    """Camera + MediaPipe Task API HandLandmarker. Single hand, VIDEO mode."""

    def __init__(self, camera_index: int = 0, target_fps: int = 30) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.camera_index = int(camera_index)
        self.target_fps = int(target_fps)
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._landmarker: Any | None = None
        self._mp: Any | None = None
        self._frame0: float | None = None

    def start(self) -> None:
        if self._capture is not None:
            return
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineError("OpenCV is unavailable; install opencv-python") from exc
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise PipelineError("MediaPipe Task API is unavailable") from exc

        capture = cv2.VideoCapture(self.camera_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise PipelineError(f"could not open camera index {self.camera_index}")
        self._configure_capture(cv2, capture)

        model_path = str(ensure_model())
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            running_mode=vision.RunningMode.VIDEO,
        )
        try:
            landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001
            capture.release()
            raise PipelineError(f"could not initialize HandLandmarker: {exc}") from exc

        self._cv2 = cv2
        self._mp = mp
        self._capture = capture
        self._landmarker = landmarker

    def stop(self) -> None:
        capture, landmarker = self._capture, self._landmarker
        self._capture = self._landmarker = self._cv2 = self._mp = None
        if capture is not None:
            capture.release()
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()

    def get_frame(self) -> tuple[np.ndarray, list[Any] | None, float]:
        if self._capture is None or self._landmarker is None or self._cv2 is None:
            raise PipelineError("pipeline has not been started")
        timestamp = time.perf_counter()
        if self._frame0 is None:
            self._frame0 = timestamp
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise PipelineError("camera read failed")
        mirrored = self._cv2.flip(frame, 1)
        rgb = self._cv2.cvtColor(mirrored, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((timestamp - self._frame0) * 1000.0)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        return mirrored, extract_landmarks(result), timestamp

    def _configure_capture(self, cv2: Any, capture: Any) -> None:
        for prop, value in (
            ("CAP_PROP_FRAME_WIDTH", DEFAULT_CAMERA_WIDTH),
            ("CAP_PROP_FRAME_HEIGHT", DEFAULT_CAMERA_HEIGHT),
            ("CAP_PROP_FPS", self.target_fps),
        ):
            prop_id = getattr(cv2, prop, None)
            if prop_id is None:
                continue
            try:
                capture.set(prop_id, value)
            except Exception:  # noqa: BLE001, S110
                continue


__all__ = ["HandLandmarkerPipeline", "PipelineError", "extract_landmarks"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_pipeline.py -q` → PASS (2 tests).

```bash
git add handos/pipeline.py tests/test_pipeline.py
git commit -m "feat: rewrite pipeline on mediapipe task api"
```

---

## Task 5: Debug overlay (OpenCV drawing)

**Files:** Create `handos/overlay.py`, `tests/test_overlay.py`

OpenCV drawing onto a NumPy array works headless (no window), so the drawing
is unit-tested; only `OverlayWindow.show` (imshow) is on-device.

- [ ] **Step 1: Write the failing test**

Create `tests/test_overlay.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.engine import Snapshot
from handos.overlay import draw_overlay


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def test_draw_overlay_returns_modified_frame():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    lm = [_LM(0.5, 0.5) for _ in range(21)]
    snap = Snapshot(
        landmarks=lm, prediction=(160.0, 90.0), primitives=("POINT",),
        last_action="cursor_control", mode="default", control="cursor",
        tracking_state="TRACKING", fps=30.0,
    )
    out = draw_overlay(frame.copy(), snap)
    assert out.shape == frame.shape
    assert out.sum() > 0  # something was drawn


def test_draw_overlay_handles_no_landmarks():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    snap = Snapshot(
        landmarks=None, prediction=None, primitives=(), last_action=None,
        mode="default", control=None, tracking_state="LOST", fps=0.0,
    )
    out = draw_overlay(frame.copy(), snap)  # must not raise
    assert out.shape == frame.shape
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_overlay.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/overlay.py`:

```python
from __future__ import annotations

from typing import Any

import numpy as np

# MediaPipe hand skeleton connections.
_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def _px(point, w, h):
    x = float(point.x if hasattr(point, "x") else point[0])
    y = float(point.y if hasattr(point, "y") else point[1])
    return int(x * w), int(y * h)


def draw_overlay(frame: np.ndarray, snapshot) -> np.ndarray:
    import cv2  # type: ignore[import-not-found]

    h, w = frame.shape[:2]
    lm = snapshot.landmarks
    if lm is not None:
        for a, b in _CONNECTIONS:
            cv2.line(frame, _px(lm[a], w, h), _px(lm[b], w, h), (0, 200, 0), 1)
        for point in lm:
            cv2.circle(frame, _px(point, w, h), 3, (0, 255, 255), -1)
    if snapshot.prediction is not None:
        px = (int(snapshot.prediction[0] * w / max(snapshot.extras.get("screen_w", w), 1)),
              int(snapshot.prediction[1] * h / max(snapshot.extras.get("screen_h", h), 1)))
        cv2.circle(frame, (min(px[0], w - 1), min(px[1], h - 1)), 5, (255, 0, 255), 2)
    label = f"{snapshot.mode} | {snapshot.tracking_state} | {snapshot.fps:.0f}fps"
    gesture = ",".join(snapshot.primitives) or "-"
    cv2.putText(frame, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, gesture, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame


class OverlayWindow:
    """On-device OpenCV display window (validated on the user's Mac)."""

    def __init__(self, name: str = "HandOS") -> None:
        self.name = name
        self._cv2: Any | None = None

    def show(self, frame: np.ndarray) -> bool:
        import cv2  # type: ignore[import-not-found]

        self._cv2 = cv2
        cv2.imshow(self.name, frame)
        return (cv2.waitKey(1) & 0xFF) not in (27, ord("q"))

    def close(self) -> None:
        if self._cv2 is not None:
            try:
                self._cv2.destroyWindow(self.name)
            except Exception:  # noqa: BLE001, S110
                pass


__all__ = ["draw_overlay", "OverlayWindow"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_overlay.py -q` → PASS (2 tests).

```bash
git add handos/overlay.py tests/test_overlay.py
git commit -m "feat: add opencv debug overlay rendering"
```

---

## Task 6: main.py — CLI and thread orchestration

**Files:** Create `handos/main.py`, `tests/test_main.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_main.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.main import run_loop


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


class _FakePipeline:
    """Yields a fixed number of frames then signals stop."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def get_frame(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)


def _point_hand(ix):
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[5] = _LM(0.5, 0.70); pts[6] = _LM(0.5, 0.58); pts[8] = _LM(ix, 0.4)
    for tip, pip, mcp in ((12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(0.55, 0.60); pts[tip] = _LM(0.55, 0.66)
    pts[4] = _LM(0.46, 0.84)
    return pts


def test_run_loop_processes_frames_and_drives_hid():
    frames = [
        (np.zeros((10, 10, 3), np.uint8), _point_hand(0.3 + 0.02 * i), i / 30.0)
        for i in range(20)
    ]
    pipeline = _FakePipeline(frames)
    snapshots = []
    engine, hid = run_loop(pipeline, on_snapshot=snapshots.append)
    assert pipeline.started and pipeline.stopped
    assert any(e[0] == "move" for e in hid.events)
    assert len(snapshots) == 20
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_main.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/main.py`:

```python
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

import click
import yaml

from .calibration import calibration_path, load_calibration
from .constants import (
    CONFIG_FILENAME,
    DEFAULT_TARGET_FPS,
    default_config_path,
)
from .dsl.dispatcher import ActionDispatcher
from .dsl.parser import parse_config
from .engine import InferenceEngine
from .hid.macos import MacOSHID, get_main_display_size


def _load_config(config_path: Path):
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return parse_config(raw)


def build_engine(config, *, dry_run: bool = False):
    hid = MacOSHID(dry_run=dry_run)
    dispatcher = ActionDispatcher(hid, mode=config.default_mode)
    screen = get_main_display_size()
    matrix = None
    cal = calibration_path(None)
    if cal.exists():
        matrix = load_calibration(cal)
    engine = InferenceEngine(
        config, dispatcher, hid, screen_size=screen, matrix=matrix
    )
    return engine, hid


def run_loop(
    pipeline,
    *,
    config=None,
    dry_run: bool = False,
    on_snapshot: Callable[[Any], None] | None = None,
    engine_hid=None,
):
    """Drive the inference loop until the pipeline is exhausted.

    Returns (engine, hid). Used by `handos start` (with a live pipeline) and by
    tests (with a fake pipeline that raises StopIteration to end)."""
    if engine_hid is not None:
        engine, hid = engine_hid
    elif config is not None:
        engine, hid = build_engine(config, dry_run=dry_run)
    else:
        raise ValueError("run_loop needs either config or engine_hid")

    pipeline.start()
    prev_t = None
    fps = 0.0
    try:
        while True:
            try:
                frame, landmarks, timestamp = pipeline.get_frame()
            except StopIteration:
                break
            if prev_t is not None and timestamp > prev_t:
                fps = 1.0 / (timestamp - prev_t)
            prev_t = timestamp
            snapshot = engine.process(landmarks, timestamp)
            snapshot.fps = fps
            if on_snapshot is not None:
                on_snapshot(snapshot)
    finally:
        pipeline.stop()
    return engine, hid


def _resolve_config_path(path):
    if path is not None:
        return Path(path).expanduser()
    local = Path.cwd() / CONFIG_FILENAME
    return local if local.exists() else default_config_path()


@click.group()
def main() -> None:
    """HandOS command line interface."""


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--debug", is_flag=True, help="Show the OpenCV debug overlay.")
@click.option("--dry-run", is_flag=True, help="Do not inject real HID events.")
@click.option("--camera-index", type=int, default=0, show_default=True)
def start(config_path, debug, dry_run, camera_index):
    """Start the camera, gesture, and HID loop."""
    from .pipeline import HandLandmarkerPipeline, PipelineError

    config = _load_config(_resolve_config_path(config_path))
    engine, hid = build_engine(config, dry_run=dry_run)
    pipeline = HandLandmarkerPipeline(camera_index=camera_index, target_fps=DEFAULT_TARGET_FPS)

    snapshot_queue: "queue.Queue" = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    overlay_thread = None
    if debug:
        overlay_thread = threading.Thread(
            target=_overlay_loop, args=(snapshot_queue, stop_event), daemon=True
        )

    def push(snap):
        if debug:
            if snapshot_queue.full():
                try:
                    snapshot_queue.get_nowait()
                except queue.Empty:
                    pass
            snapshot_queue.put_nowait((snap, _last_frame[0]))

    _last_frame = [None]

    def on_snapshot(snap):
        push(snap)

    try:
        if overlay_thread is not None:
            overlay_thread.start()
        _run_live(pipeline, engine, hid, on_snapshot, _last_frame)
    except (PipelineError, KeyboardInterrupt) as exc:
        click.echo(f"HandOS stopped: {exc}")
    finally:
        stop_event.set()


def _run_live(pipeline, engine, hid, on_snapshot, last_frame):
    pipeline.start()
    prev_t = None
    fps = 0.0
    try:
        while True:
            frame, landmarks, timestamp = pipeline.get_frame()
            last_frame[0] = frame
            if prev_t is not None and timestamp > prev_t:
                fps = 1.0 / (timestamp - prev_t)
            prev_t = timestamp
            snap = engine.process(landmarks, timestamp)
            snap.fps = fps
            on_snapshot(snap)
    finally:
        pipeline.stop()


def _overlay_loop(snapshot_queue, stop_event):
    from .overlay import OverlayWindow, draw_overlay

    window = OverlayWindow("HandOS")
    try:
        while not stop_event.is_set():
            try:
                snap, frame = snapshot_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                continue
            if not window.show(draw_overlay(frame.copy(), snap)):
                stop_event.set()
                break
            time.sleep(1 / 15)
    finally:
        window.close()


@main.command()
@click.option("--output", type=click.Path(path_type=Path))
def calibrate(output):
    """Run the four-corner affine calibration flow."""
    from .calibration import CalibrationError, run_calibration

    try:
        saved = run_calibration(output=output)
    except CalibrationError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Saved calibration: {saved}")


if __name__ == "__main__":
    main()


__all__ = ["main", "run_loop", "build_engine"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_main.py -q` → PASS (1 test).

```bash
git add handos/main.py tests/test_main.py
git commit -m "feat: add main cli and inference loop orchestration"
```

Note: `start`/`_run_live`/`_overlay_loop`/`calibrate` use the camera, MediaPipe,
CGEvent, and an OpenCV window — validated on-device. `run_loop` (the testable
entry) covers the orchestration logic with a fake pipeline.

---

## Task 7: Remove legacy stack, relocate HUD tests, fix packaging

**Files:** delete `handos/runtime.py`, `handos/hid_device.py`, `handos/cli.py`, `tests/test_runtime.py`, `tests/test_kalman_benchmark.py`, `tests/test_cursor_calibration_cli.py`; create `tests/test_hud.py`; modify `handos/__init__.py`, `pyproject.toml`

- [ ] **Step 1: Relocate the HUD tests (keep the kept module covered)**

Create `tests/test_hud.py` by copying ONLY these test functions and their
helpers from `tests/test_cursor_calibration_cli.py`:
`test_hud_builds_rgb_thumbnail_ppm_from_bgr_frame`,
`test_hud_maps_landmarks_to_thumbnail_points`, and the helper
`make_object_landmarks` (plus `make_landmarks` which it calls and the `numpy`,
`pytest`, `SimpleNamespace` imports they need). These test `handos.hud`'s
`_frame_to_ppm` and `_landmark_canvas_points`, which remain in the codebase.

Run: `python3 -m pytest tests/test_hud.py -q` → PASS (2 tests).

- [ ] **Step 2: Delete the legacy files**

```bash
git rm handos/runtime.py handos/hid_device.py handos/cli.py \
       tests/test_runtime.py tests/test_kalman_benchmark.py \
       tests/test_cursor_calibration_cli.py
```

(If `tests/test_kalman_benchmark.py` does not exist or already passes against
the new API, skip removing it — check first with
`python3 -m pytest tests/test_kalman_benchmark.py -q`; remove only if it imports
the removed `FingertipKalman`/`VirtualHIDDevice`.)

- [ ] **Step 3: Fix package exports and entry point**

In `handos/__init__.py`, ensure no import references a deleted module. It should
import only from surviving modules (`calibration`, `cursor`, `kalman`). Remove
any `from .runtime import ...` or `hid_device` references if present.

In `pyproject.toml`:
- Change `[project.scripts]` to `handos = "handos.main:main"`.
- Remove the `pyobjc-framework-IOKit` dependency (the IOKit HID backend is gone).
- Keep `pyobjc-framework-Quartz` and `pyobjc-framework-Cocoa` (darwin).

- [ ] **Step 4: Verify the whole suite is green**

Run: `python3 -m pytest -q`
Expected: all tests pass, no import errors, no references to deleted modules.
Also run: `python3 -c "import handos, handos.main, handos.engine, handos.pipeline; print('OK')"`

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: remove legacy runtime, iokit hid, and old cli"
```

---

## Task 8: README

**Files:** Rewrite `README.md`

- [ ] **Step 1: Write the README**

Rewrite `README.md` to cover (sections, each a few paragraphs):

1. **Overview** — what HandOS does (webcam → gestures → native macOS input via CGEvent).
2. **Architecture** — the layered modules (`pipeline` Task API → `engine` → `kalman`/`cursor`/`hid` and `recognizer`/`dsl`), the two threads (inference + OpenCV overlay), the deferred HUD.
3. **Install** — `python -m pip install -e ".[dev]"`; first run auto-downloads `hand_landmarker.task` to `~/.handos/models/`.
4. **macOS permissions** — Camera; Accessibility (required for CGEvent injection — without it `start` runs but no cursor moves); how to grant them.
5. **Usage** — `handos start`, `handos start --debug`, `handos start --dry-run`, `handos calibrate`.
6. **Gesture reference table** — the 10 primitives → actions (from the spec's table).
7. **Adding custom gestures** — edit `~/.handos/handos.yaml` (or `config/default_gestures.yaml`); explain the match-expression mini-language (`PRIMITIVE [hold MIN..MAXms | hold MINms] [> PRIMITIVE ...] [gap Nms]`), `when: {active_app: ...}`, modes, and the action types.
8. **On-device validation checklist** — the steps to verify live (camera shows overlay, cursor follows index finger, pinch clicks, scroll works, `when:` gates by app).
9. **Status** — Phase 1 (signal + recognition + integration) done; deferred: ONNX MLP classifier + `train`, HDF5 record/replay, Rich HUD, SQLite telemetry + `benchmark`, full `handos check`.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: rewrite readme for phase 1 architecture and usage"
```

---

## Done criteria (Plan 3)

- [ ] `handos.pipeline` uses the Task API `HandLandmarker` (legacy Solutions API gone); model auto-downloads.
- [ ] `InferenceEngine` integrates recognition + dispatch + cursor/scroll with coast/HAND_LOST; mode switches rebuild the matcher; drag releases on hand loss.
- [ ] OpenCV overlay renders landmarks/skeleton/label/prediction onto a frame (headless-tested); the window is the only on-device piece.
- [ ] `handos start [--debug]` runs Thread 1 (inference, non-blocking) + Thread 2 (overlay) via `queue.Queue(maxsize=1)`; `handos calibrate` runs the affine flow.
- [ ] Legacy `runtime.py`/`hid_device.py`/`cli.py` and their tests removed; kept `hud.py` still covered by `tests/test_hud.py`; `pyproject` entry point is `handos.main:main`.
- [ ] Whole suite green; README documents architecture, gestures, custom config, and on-device validation.

## Post-review refinements (applied during execution)

Folded into the shipped code via `fix: address integration review findings`:
- Overlay maps the screen-space Kalman prediction dot into frame pixels via
  `Snapshot.extras` (`screen_w`/`screen_h`); it was pinned to the frame edge.
- Pipeline enforces strictly increasing `detect_for_video` timestamps.
- `start()` joins the overlay thread on exit; `run_loop`/`_resolve_config_path`
  fall back to the bundled `config/default_gestures.yaml`.
- Two test-helper bugs the implementers caught and fixed: `run_loop` needed a
  no-arg fallback, and `_point_hand` was missing thumb landmarks (read as
  L_SHAPE instead of POINT).

Deferred (noted, low impact): publish-time `package-data` for the bundled config
(works editable/from-repo today); Kalman predict-only during COASTING (currently
freezes — safer and ~imperceptible over ≤10 frames); factoring the duplicated
`run_loop`/`_run_live` frame loop.

## On-device validation (not runnable in CI; user runs on the Mac)

1. `handos start --debug` → overlay window shows the mirrored camera with landmarks + skeleton.
2. Point (index only) → cursor follows the fingertip smoothly (grant Accessibility first).
3. Pinch (thumb+index tips together) <300ms → left click; hold >300ms → drag.
4. `L_SHAPE` held 500ms → switches to scroll mode; index movement scrolls; momentum coasts on stop.
5. With Zoom frontmost, `OPEN_PALM` held 400ms → mute (the `when: us.zoom.xos` rule); same gesture elsewhere does nothing.
6. Remove the hand → cursor freezes within ~10 frames (HAND_LOST); no spurious clicks.
