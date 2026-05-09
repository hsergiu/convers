"""Recorder contract — see `MODULARIZATION_PLAN.md` §15.

A recorder is a *sink* on the perceptual chain (not a transformer) — it
subscribes to audio frames, video frames, and conversation events and
persists them to disk in a privacy-aware way. Concrete implementations
(``null`` for the disabled path, ``local_files`` for the v1 default,
``ffmpeg_segment`` for hardware-encoded video later) all satisfy this
Protocol so the orchestrator never branches on whether recording is
active.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from voice_agent.contracts.types import AudioFrame, ConversationEvent, VideoFrame


@dataclass
class Segment:
    """One rotated chunk of a recording."""

    started_at: datetime
    duration_s: float
    audio_path: Optional[Path]
    video_path: Optional[Path]
    transcript_path: Optional[Path]
    bytes_on_disk: int


@runtime_checkable
class RecorderProvider(Protocol):
    """Persists audio/video/event streams as on-disk segments.

    ``enabled`` is part of the Protocol so the agent can cheaply skip
    cross-thread work when recording is off, without having to know the
    concrete provider type. Disabled ≠ ``null`` provider — any provider may
    be configured ``enabled=False`` in v1 (e.g. for the per-session
    ``--private`` flag from §15.6).
    """

    name: str
    enabled: bool

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    async def write_audio(self, frame: AudioFrame) -> None: ...

    async def write_video(self, frame: VideoFrame) -> None: ...

    async def write_event(self, event: ConversationEvent) -> None: ...

    async def rotate(self) -> Segment: ...

    async def pause(self) -> None: ...

    async def resume(self) -> None: ...

    def list_segments(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[Segment]: ...


__all__ = ["Segment", "RecorderProvider"]
