"""Cross-layer event emit helper.

A single ``emit(src, evt, **data)`` call from anywhere in the agent
goes to the currently-bound :class:`EventSink`. The agent's bootstrap
wires the configured sink (default ``null``) at startup and tears it
down at shutdown.

Why a module-level singleton: every layer needs to emit (the sync
streaming loop, asyncio tasks, FastAPI handlers, the user-annotation
HTTP path). Plumbing a sink object through every call site would
double the surface for zero benefit when there's exactly one
sink-per-process.

Why "never raise": telemetry must not be able to crash the agent.
Emit failures get logged as WARNING and counted; the conversation
loop keeps going.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

from voice_agent.contracts.events import EventSink

LOGGER = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SINK: Optional[EventSink] = None


def init(sink: EventSink) -> None:
    """Bind the active sink. Replaces any prior sink without closing it
    (the caller is responsible for the prior sink's lifecycle)."""

    global _SINK
    with _LOCK:
        _SINK = sink


def emit(src: str, evt: str, **data: Any) -> None:
    """Emit one event. Safe to call from any thread; never raises."""

    sink = _SINK  # snapshot — lock-free read is fine for a pointer swap
    if sink is None:
        return
    try:
        sink.emit(src, evt, data)
    except Exception as exc:  # pragma: no cover - sinks are supposed to swallow
        LOGGER.warning("event sink %r raised on emit: %s", getattr(sink, "name", "?"), exc)


def current() -> Optional[EventSink]:
    """Inspect the active sink (mainly for tests + diagnose CLI)."""

    return _SINK


def shutdown() -> None:
    """Unbind the active sink. The caller still has to ``await`` its
    teardown — this only nulls the singleton so further emits no-op."""

    global _SINK
    with _LOCK:
        _SINK = None


__all__ = ["init", "emit", "current", "shutdown"]
