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
