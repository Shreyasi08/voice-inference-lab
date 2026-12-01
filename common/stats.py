"""Latency helpers shared by every benchmark in the lab.

Tail latency (p95/p99) is what customers feel in real-time voice, so every
script reports it, not just the mean.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np


def summarize(latencies_s: list[float], label: str = "") -> dict:
    a = np.asarray(latencies_s, dtype=np.float64) * 1000.0  # -> ms
    if a.size == 0:
        return {"label": label, "n": 0}
    return {
        "label": label,
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def print_table(rows: list[dict]) -> None:
    cols = ["label", "n", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"]
    extra = sorted({k for r in rows for k in r} - set(cols))
    cols += extra
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols))


def _fmt(v) -> str:
    if isinstance(v, float):
        # Small values (e.g. parity errors ~1e-5) would print as "0.0" and hide the signal.
        if v != 0 and abs(v) < 0.05:
            return f"{v:.1e}"
        return f"{v:.1f}"
    return "" if v is None else str(v)


@contextmanager
def timer(store: list[float]):
    t0 = time.perf_counter()
    yield
    store.append(time.perf_counter() - t0)
