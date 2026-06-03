# HandOS `check` Command Implementation Plan (Phase 2, Plan B)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `handos check` to verify and print status for Camera permission, Accessibility permission, Screen Recording permission, and a MediaPipe fps benchmark (warn below 20fps).

**Architecture:** A pure orchestrator (`run_checks`, `format_results`, `CheckResult`) iterates a list of `(name, probe)` pairs; each probe returns `(ok, detail)` and any raised exception becomes a failed result. The four real probes (camera/accessibility/screen-recording/fps) are thin, lazily-imported, OS-touching functions validated on-device; the orchestration and the command are unit-tested with fake probes.

**Tech Stack:** Click, OpenCV (camera/fps), PyObjC (`ApplicationServices.AXIsProcessTrusted`, `Quartz.CGDisplayCreateImage`), the Phase 1 pipeline.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase2-observability-design.md`

**Not headless-testable (validated on the user's Mac):** the four real probes touch the camera, the macOS Accessibility/Screen-Recording TCC state, and MediaPipe. Everything else (the orchestrator, formatting, the command wiring, exit behavior) is unit-tested with fakes here.

---

## File structure (this plan)

- Create: `handos/check.py` — `CheckResult`, `run_checks`, `format_results`, the four probes, `default_checks`
- Modify: `handos/main.py` — `check` command
- Tests: `tests/test_check.py`

Gate: this plan's test files plus the full suite green.

---

## Task 1: Check orchestrator (pure logic)

**Files:** Create `handos/check.py`, `tests/test_check.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_check.py`:

```python
from __future__ import annotations

from handos.check import CheckResult, format_results, run_checks


def test_run_checks_collects_results():
    checks = [
        ("camera", lambda: (True, "opened")),
        ("accessibility", lambda: (False, "not trusted")),
    ]
    results = run_checks(checks)
    assert results == [
        CheckResult("camera", True, "opened"),
        CheckResult("accessibility", False, "not trusted"),
    ]


def test_run_checks_turns_exceptions_into_failures():
    def boom():
        raise RuntimeError("kaboom")

    results = run_checks([("x", boom)])
    assert results[0].ok is False
    assert "kaboom" in results[0].detail


def test_format_results_marks_ok_and_fail():
    out = format_results([
        CheckResult("camera", True, "opened"),
        CheckResult("accessibility", False, "not trusted"),
    ])
    assert "camera" in out
    assert "accessibility" in out
    # ok rows and fail rows are visually distinct
    assert out.count("OK") >= 1
    assert "FAIL" in out
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_check.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/check.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run_checks(checks) -> list[CheckResult]:
    """Run each (name, probe) pair; a raised exception becomes a failed result."""
    results: list[CheckResult] = []
    for name, probe in checks:
        try:
            ok, detail = probe()
        except Exception as exc:  # noqa: BLE001 (probes are OS-touching)
            ok, detail = False, f"error: {exc}"
        results.append(CheckResult(name, bool(ok), str(detail)))
    return results


def format_results(results) -> str:
    lines = []
    for r in results:
        mark = "OK  " if r.ok else "FAIL"
        lines.append(f"[{mark}] {r.name}: {r.detail}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_check.py -q` → PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/check.py tests/test_check.py
git commit -m "feat: add check orchestrator and result formatting"
```

---

## Task 2: The four probes + default_checks

**Files:** Modify `handos/check.py`; Test `tests/test_check.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_check.py`:

```python
from types import SimpleNamespace


def test_camera_probe_ok_with_fake_cv2(monkeypatch):
    from handos import check

    class _Cap:
        def isOpened(self):
            return True

        def read(self):
            return True, object()

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(VideoCapture=lambda idx: _Cap())
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)
    ok, detail = check.probe_camera()
    assert ok is True


def test_camera_probe_fails_when_not_opened(monkeypatch):
    from handos import check

    class _Cap:
        def isOpened(self):
            return False

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(VideoCapture=lambda idx: _Cap())
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)
    ok, detail = check.probe_camera()
    assert ok is False


def test_fps_probe_uses_injected_pipeline():
    from handos import check
    import numpy as np

    class _Pipe:
        def __init__(self):
            self.n = 0

        def start(self):
            pass

        def stop(self):
            pass

        def get_frame(self):
            self.n += 1
            return np.zeros((4, 4, 3), np.uint8), None, self.n * 0.01

    # clock advances 0.01s per frame; 5s budget -> ~500 frames -> ~100 fps
    clock = {"t": 0.0}

    def now():
        clock["t"] += 0.01
        return clock["t"]

    ok, detail = check.probe_fps(pipeline=_Pipe(), duration_s=0.1, now=now)
    assert "fps" in detail.lower()
    assert isinstance(ok, bool)


def test_default_checks_returns_named_probes():
    from handos import check
    names = [name for name, _ in check.default_checks()]
    assert "camera" in names
    assert "accessibility" in names
    assert "screen_recording" in names
    assert "mediapipe_fps" in names
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_check.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Append to `handos/check.py`:

```python
from .constants import DEFAULT_FPS_BENCHMARK_SECONDS, DEFAULT_MIN_FPS


def probe_camera(camera_index: int = 0):
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            return False, "camera could not be opened (permission or in use)"
        ok, _frame = cap.read()
        if not ok:
            return False, "camera opened but no frame (grant Camera permission)"
        return True, "camera opens and delivers frames"
    finally:
        cap.release()


def probe_accessibility():
    from ApplicationServices import AXIsProcessTrusted  # type: ignore[import-not-found]

    trusted = bool(AXIsProcessTrusted())
    if trusted:
        return True, "process is trusted for input control"
    return False, "not trusted (grant Accessibility to inject cursor/keys)"


def probe_screen_recording():
    import Quartz  # type: ignore[import-not-found]

    image = Quartz.CGDisplayCreateImage(Quartz.CGMainDisplayID())
    if image is None:
        return False, "screen capture blocked (grant Screen Recording)"
    return True, "screen capture permitted"


def probe_fps(
    *,
    pipeline=None,
    duration_s: float = DEFAULT_FPS_BENCHMARK_SECONDS,
    now=None,
):
    import time

    if now is None:
        now = time.perf_counter
    if pipeline is None:
        from .pipeline import HandLandmarkerPipeline

        pipeline = HandLandmarkerPipeline()
    pipeline.start()
    frames = 0
    start = now()
    try:
        while now() - start < duration_s:
            pipeline.get_frame()
            frames += 1
    finally:
        pipeline.stop()
    elapsed = max(now() - start, 1e-6)
    fps = frames / elapsed
    ok = fps >= DEFAULT_MIN_FPS
    note = "" if ok else f" (below {DEFAULT_MIN_FPS} fps target)"
    return ok, f"{fps:.1f} fps over {elapsed:.1f}s{note}"


def default_checks() -> list:
    return [
        ("camera", probe_camera),
        ("accessibility", probe_accessibility),
        ("screen_recording", probe_screen_recording),
        ("mediapipe_fps", probe_fps),
    ]
```

Add these constants to `handos/constants.py` (and to `__all__`):

```python
DEFAULT_FPS_BENCHMARK_SECONDS = 5.0
DEFAULT_MIN_FPS = 20.0
```

Also add `"pyobjc-framework-ApplicationServices>=9.0; sys_platform == 'darwin'"`
to `dependencies` in `pyproject.toml` so `AXIsProcessTrusted` is importable
on-device (it is not pulled in by Quartz/Cocoa). The probe still degrades
gracefully to a FAIL result if the import is missing.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_check.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add handos/check.py handos/constants.py tests/test_check.py
git commit -m "feat: add camera, accessibility, screen-recording, and fps probes"
```

---

## Task 3: `handos check` command

**Files:** Modify `handos/main.py`; Test `tests/test_check.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_check.py`:

```python
from click.testing import CliRunner


def test_check_command_prints_results(monkeypatch):
    from handos import check as check_mod
    from handos.main import main

    monkeypatch.setattr(
        check_mod,
        "default_checks",
        lambda: [
            ("camera", lambda: (True, "ok")),
            ("accessibility", lambda: (False, "not trusted")),
        ],
    )
    result = CliRunner().invoke(main, ["check"])
    assert result.exit_code == 0
    assert "camera" in result.output
    assert "accessibility" in result.output
    assert "FAIL" in result.output
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_check.py::test_check_command_prints_results -q` → FAIL.

- [ ] **Step 3: Implement the command**

In `handos/main.py`, add the command (after `benchmark`):

```python
@main.command()
def check():
    """Verify camera, accessibility, screen-recording, and fps readiness."""
    from .check import default_checks, format_results, run_checks

    results = run_checks(default_checks())
    click.echo(format_results(results))
```

(Import inside the function so `handos.check.default_checks` can be monkeypatched
by tests and so the OS-touching probes are not imported until invoked.)

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_check.py -q` → PASS.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add handos/main.py tests/test_check.py
git commit -m "feat: add handos check command"
```

---

## Done criteria (Plan B)

- [ ] `run_checks` runs probes and converts exceptions to failed results; `format_results` renders OK/FAIL rows.
- [ ] Four probes exist (camera, accessibility, screen_recording, mediapipe_fps); the camera and fps probes are unit-tested with fakes; `default_checks` names all four.
- [ ] `handos check` prints the results table and exits 0; tested with monkeypatched probes.
- [ ] Full suite green.

## On-device validation
- `handos check` → prints OK/FAIL for Camera, Accessibility, Screen Recording, and a ~5s MediaPipe fps figure (warns if <20fps). Grant the failing permissions in System Settings → Privacy & Security and re-run.
