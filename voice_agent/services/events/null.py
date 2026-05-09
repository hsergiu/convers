"""No-op event sink — the privacy/quiet default."""

from __future__ import annotations

from typing import Any, Dict

from voice_agent.contracts.events import EventSink
from voice_agent.registry import register_provider


class NullEventSink:
    """Discards every event. Use when telemetry must be off."""

    name = "null"

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return None

    async def teardown(self) -> None:
        return None

    def emit(self, src: str, evt: str, data: Dict[str, Any]) -> None:
        return None


register_provider("event_sink", "null", NullEventSink)


_: "EventSink" = NullEventSink()  # type: ignore[abstract]


__all__ = ["NullEventSink"]
