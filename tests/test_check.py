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
