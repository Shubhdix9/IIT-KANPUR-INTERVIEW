"""Structured error diagnostics and CPU/RAM latency profiling."""

from __future__ import annotations

import os
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Any, Iterator

import psutil


@dataclass
class StepDiagnostic:
    ok: bool
    step: str
    elapsed_ms: float
    rss_before_mib: float
    rss_after_mib: float
    peak_rss_mib: float
    error_type: str | None = None
    message: str | None = None
    traceback_tail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def current_rss_mib() -> float:
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024.0 * 1024.0)


@contextmanager
def profile_step(step_name: str) -> Iterator[dict[str, Any]]:
    """Profile latency (ms) and process RSS (MiB) and capture structured failure info."""
    result: dict[str, Any] = {"step": step_name, "ok": True}
    rss_before = current_rss_mib()
    t0 = time.perf_counter()
    try:
        yield result
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = current_rss_mib()
        tb_lines = traceback.format_exc().strip().splitlines()
        diag = StepDiagnostic(
            ok=False,
            step=step_name,
            elapsed_ms=round(elapsed_ms, 2),
            rss_before_mib=round(rss_before, 2),
            rss_after_mib=round(rss_after, 2),
            peak_rss_mib=round(max(rss_before, rss_after), 2),
            error_type=type(exc).__name__,
            message=str(exc),
            traceback_tail="\n".join(tb_lines[-6:]),
        )
        result["diagnostic"] = diag.to_dict()
        result["ok"] = False
    else:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = current_rss_mib()
        diag = StepDiagnostic(
            ok=True,
            step=step_name,
            elapsed_ms=round(elapsed_ms, 2),
            rss_before_mib=round(rss_before, 2),
            rss_after_mib=round(rss_after, 2),
            peak_rss_mib=round(max(rss_before, rss_after), 2),
        )
        result["diagnostic"] = diag.to_dict()
