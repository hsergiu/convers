"""Transport contract — see `MODULARIZATION_PLAN.md` §11.7.

A transport is the *9th* perceptual contract: it owns the boundary between
the agent and the outside world (microphone + speakers + camera locally, or
a phone-as-sensor over WebSocket / WebRTC / NDI). Capability flags let the
orchestrator wire only the streams a given adapter actually supplies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Protocol, runtime_checkable

from voice_agent.contracts.types import AudioChunk, AudioFrame, VideoFrame


@dataclass(frozen=True)
class TransportCapabilities:
    audio_in: bool
    audio_out: bool
    video_in: bool = False
    video_out: bool = False
    data_channel: bool = False


@runtime_checkable
class TransportProvider(Protocol):
    """Inbound capture + outbound playback for a single peer."""

    name: str
    capabilities: TransportCapabilities

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    def audio_in(self) -> AsyncIterator[AudioFrame]: ...

    def video_in(self) -> AsyncIterator[VideoFrame]: ...

    async def audio_out(self, audio_iter: AsyncIterator[AudioChunk]) -> None: ...


__all__ = ["TransportCapabilities", "TransportProvider"]
