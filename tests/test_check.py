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
