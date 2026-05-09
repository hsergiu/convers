"""Event sink contract — the cross-layer debug timeline.

Every meaningful boundary in the agent (VAD detection, STT transcribe,
LLM generation, TTS synth, TTS chunks, browser audio scheduling, user
annotations) emits one timestamped event into a single stream. The
purpose is purely diagnostic: when a cross-layer bug shows up ("first
half of TTS missing"), one append-only event log is dramatically
easier to read than correlating five separate sources by eye.

The contract is intentionally schemaless — sinks persist whatever
``data`` payload the emitter handed over. Adding a new event type
doesn't require a sink change.

This is the 10th provider contract (alongside vad/stt/tts/llm/memory/
recorder/graph/emotion/vision/transport from §3 + §11.7). Discovery is
via the ``convers.event_sink`` entry-point group.
"""

from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


@runtime_checkable
class EventSink(Protocol):
    """Append-only sink for timestamped events.

    Implementations MUST be safe to call ``emit()`` from any thread —
    the agent's streaming loop, the asyncio loop, the FastAPI handler
    threads, and the user-annotation HTTP path all hit it concurrently.
    """

    name: str

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    def emit(self, src: str, evt: str, data: Dict[str, Any]) -> None:
        """Persist one event. Must not raise; failures are diagnostics
        themselves and should be logged at WARNING but never propagate."""
        ...


__all__ = ["EventSink"]
