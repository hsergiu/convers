"""JSONL event sink — append timestamped events to one file per session.

Default writer for the cross-layer debug timeline. Each emit call adds
one line ``{"ts": <epoch>, "src": ..., "evt": ..., "data": ...}`` to the
session file.

**Architecture**: a `queue.Queue` decouples ``emit()`` (called on the
agent's audio path, the asyncio loop, FastAPI handler threads, etc.)
from a single dedicated writer thread that owns the file. ``emit()``
does ``json.dumps`` (~10–30 µs) + ``put_nowait`` (sub-µs); it never
takes the file lock and never does a syscall. Under queue pressure the
oldest events are dropped and a counter is logged — telemetry must
not block the audio path. (Without this, ``pump_out`` could stall on
``fh.write`` long enough to delay barge-in stop frames; see
MODULARIZATION_PLAN.md and the sub-2 s first-audio target.)

Per-session file naming makes it trivial to compare runs and to throw
the file away when you don't need it.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import logging
import queue
import threading
import time
from pathlib import Path, PurePath
from typing import Any, Dict, Optional, TextIO

from voice_agent.contracts.events import EventSink
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)

# Bounded queue prevents emit() from blocking the audio path under
# pathological telemetry rates. 4096 events at typical event sizes
# (~150 B) caps memory at ~600 KB even when the writer thread stalls.
_QUEUE_MAXSIZE = 4096

# How often the writer wakes to check `_stop_event`. Idle CPU cost is
# zero (the get() blocks on the queue), so this only bounds the
# teardown-to-thread-exit latency.
_WRITER_POLL_S = 0.5


class JsonlEventSink:
    """Append-only JSONL writer with a background writer thread."""

    name = "jsonl"

    def __init__(self) -> None:
        self._path: Optional[Path] = None
        self._fh: Optional[TextIO] = None
        self._queue: "queue.Queue[str]" = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._writer: Optional[threading.Thread] = None
        # Stop signal for the writer thread. Using an Event (not a
        # sentinel queued up like the previous design) means teardown
        # can never get stuck on a full queue — the writer wakes on
        # its own poll cadence and observes the flag.
        self._stop_event = threading.Event()
        # Counters + a lock for them only. The writer thread is the
        # single owner of `_fh`, so no lock is needed there.
        self._counter_lock = threading.Lock()
        self._dropped: int = 0  # emit() couldn't enqueue (queue full)
        self._write_errors: int = 0  # writer thread saw an OS error

    async def setup(self, cfg: Dict[str, Any]) -> None:
        directory = Path(cfg.get("path") or "./voice_agent_data/events").expanduser()
        directory.mkdir(parents=True, exist_ok=True)

        # Per-session file so each agent run has its own timeline.
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"session-{stamp}.jsonl"
        self._path = path

        # Line-buffered (`buffering=1`) means each `\n`-terminated write
        # flushes — `tail -f` shows live events. Cost is paid by the
        # writer thread, not the audio path.
        self._fh = open(path, "a", encoding="utf-8", buffering=1)

        self._writer = threading.Thread(
            target=self._writer_loop,
            name="event-sink-jsonl",
            daemon=True,
        )
        self._writer.start()
        LOGGER.info("📝 events → %s", path)

    async def teardown(self) -> None:
        # Signal the writer thread, then wait for it to drain whatever's
        # already in the queue and exit. Using an Event instead of an
        # in-queue sentinel makes teardown robust to a full queue (the
        # original sentinel-based design could leak the writer thread
        # if `put(sentinel, timeout=2.0)` ever raised `queue.Full`).
        self._stop_event.set()
        if self._writer is not None and self._writer.is_alive():
            self._writer.join(timeout=3.0)
            if self._writer.is_alive():
                LOGGER.warning(
                    "event sink writer thread did not exit within 3s — "
                    "file may be left open until interpreter exit"
                )
        self._writer = None

        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                fh.close()
            except Exception:  # pragma: no cover
                pass

        with self._counter_lock:
            dropped = self._dropped
            errors = self._write_errors
        if dropped or errors:
            LOGGER.warning(
                "event sink shutdown: %d dropped on emit, %d write errors",
                dropped, errors,
            )

    def emit(self, src: str, evt: str, data: Dict[str, Any]) -> None:
        # Encode on the calling thread so encoding errors surface here
        # rather than vanishing into a background thread.
        try:
            line = json.dumps(
                {"ts": time.time(), "src": src, "evt": evt, "data": data},
                separators=(",", ":"),
                default=_jsonable,
            )
        except Exception as exc:  # pragma: no cover - _jsonable handles most cases
            LOGGER.warning("event encode failed: src=%s evt=%s err=%s", src, evt, exc)
            return

        try:
            self._queue.put_nowait(line)
        except queue.Full:
            with self._counter_lock:
                self._dropped += 1
                count = self._dropped
            # Log on first drop + decade boundaries so we don't spam.
            if count == 1 or count in (10, 100, 1000) or count % 10000 == 0:
                LOGGER.warning(
                    "event sink queue full, drops cumulative: %d (consider raising "
                    "_QUEUE_MAXSIZE or filtering high-volume events)", count,
                )

    def _writer_loop(self) -> None:
        """Single owner of `_fh`. Drains the queue until shutdown.

        Wakes every ``_WRITER_POLL_S`` even when idle to observe
        ``_stop_event``, so teardown is bounded by that interval rather
        than depending on a sentinel reaching the queue.
        """

        while not self._stop_event.is_set():
            try:
                line = self._queue.get(timeout=_WRITER_POLL_S)
            except queue.Empty:
                continue
            self._write_line(line)
        # Drain anything still queued at shutdown so the close below
        # doesn't truncate the timeline mid-burst. Bounded by the
        # queue's maxsize so this terminates.
        while True:
            try:
                line = self._queue.get_nowait()
            except queue.Empty:
                break
            self._write_line(line)

    def _write_line(self, line: str) -> None:
        fh = self._fh
        if fh is None:
            return
        try:
            fh.write(line)
            fh.write("\n")
        except Exception as exc:  # pragma: no cover - disk full / FD revoked
            with self._counter_lock:
                self._write_errors += 1
                count = self._write_errors
            if count == 1 or count % 100 == 0:
                LOGGER.warning("event write failed (cumulative: %d): %s", count, exc)

    @property
    def path(self) -> Optional[Path]:
        return self._path

    @property
    def dropped(self) -> int:
        with self._counter_lock:
            return self._dropped


def _jsonable(obj: Any) -> Any:
    """JSON-fallback for values json.dumps can't natively handle.

    Emits structured substitutes for common types (`Path`, dataclasses,
    numpy scalars/arrays, sets, bytes). For genuinely unknown types,
    returns a marker dict — *not* a bare ``repr``, because a plain
    string silently corrupts the very debugging session this sink
    exists to enable (e.g., a `Path` becoming ``"PosixPath('/x')"``
    instead of ``"/x"``).
    """

    # Numpy scalars and arrays are common in audio/STT data.
    try:
        import numpy as np  # type: ignore

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover - numpy is a core dep
        pass

    if isinstance(obj, PurePath):
        return str(obj)

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        try:
            return dataclasses.asdict(obj)
        except Exception:
            pass

    if isinstance(obj, (set, frozenset)):
        # Best-effort stable order. Custom elements with broken
        # ``__repr__`` would otherwise raise here and the whole emit
        # would be dropped — fall through to the unencodable marker
        # instead.
        try:
            return sorted(obj, key=repr)
        except Exception:
            return list(obj)

    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")

    # Last resort: structured marker so downstream parsers see a real
    # JSON object rather than a string that pretends to be the value.
    return {
        "_unencodable": True,
        "type": type(obj).__name__,
        "repr": repr(obj)[:200],
    }


register_provider("event_sink", "jsonl", JsonlEventSink)


_: "EventSink" = JsonlEventSink()  # type: ignore[abstract]


__all__ = ["JsonlEventSink"]
