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
