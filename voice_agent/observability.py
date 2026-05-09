"""Per-stage timing spans (the tiny version).

Per `MODULARIZATION_PLAN.md` §5 Phase 8 / §16.9 Phase 7 — full OTel is
overkill for a single-process voice agent today, but we still need to
answer "where's the latency?" without sprinkling ``time.time()`` calls
through the codebase. This module provides:

* ``span(name)`` context manager that records start/end and emits a
  structured log line on exit, plus stashes the duration on a per-process
  ``RingBuffer`` so the ``voice_agent diagnose`` CLI can read recent
  per-stage latencies without parsing the log.
* A ``span_data()`` accessor that returns a snapshot for the diagnose CLI
  + tests.

If/when OTel is needed, this is one ``opentelemetry.trace.get_tracer``
call away — keep the surface tiny.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from typing import Deque, Dict, Iterator, List, Optional, Tuple

LOGGER = logging.getLogger("voice_agent.spans")

_LOCK = threading.Lock()
_RING_SIZE = 256
_SPANS: Dict[str, Deque[float]] = {}


@contextlib.contextmanager
def span(name: str) -> Iterator[None]:
    """Time a block of code; record duration into the in-process ring."""

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        _record(name, elapsed)


def record_span(name: str, duration_s: float) -> None:
    """Public hook for callers that already have a duration measured."""

    _record(name, max(0.0, float(duration_s)))


def _record(name: str, elapsed: float) -> None:
    with _LOCK:
        ring = _SPANS.get(name)
        if ring is None:
            ring = deque(maxlen=_RING_SIZE)
            _SPANS[name] = ring
        ring.append(elapsed)
    LOGGER.debug("span %s took %.3fs", name, elapsed)


def span_data() -> Dict[str, List[float]]:
    """Return a snapshot ``{name: [durations…]}`` ordered newest-last."""

    with _LOCK:
        return {name: list(ring) for name, ring in _SPANS.items()}


def percentiles(name: str) -> Optional[Tuple[float, float, float, float, float]]:
    """Return ``(min, p50, p90, p99, max)`` for a span name, or ``None``."""

    with _LOCK:
        ring = _SPANS.get(name)
        if not ring:
            return None
        sorted_d = sorted(ring)
    n = len(sorted_d)
    return (
        sorted_d[0],
        sorted_d[int(0.5 * (n - 1))],
        sorted_d[int(0.9 * (n - 1))],
        sorted_d[int(0.99 * (n - 1))],
        sorted_d[-1],
    )


def reset() -> None:
    with _LOCK:
        _SPANS.clear()


__all__ = ["span", "record_span", "span_data", "percentiles", "reset"]
