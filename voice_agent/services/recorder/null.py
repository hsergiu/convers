"""No-op recorder.

Used as the default when ``recorder.enabled = false`` so the orchestrator
can call ``await recorder.write_*(...)`` unconditionally without branching
on whether persistence is on. Hot-path calls are cheap (single attribute
load + return).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from voice_agent.contracts.recorder import RecorderProvider, Segment
from voice_agent.contracts.types import AudioFrame, ConversationEvent, VideoFrame
from voice_agent.registry import register_provider


class NullRecorder:
    """``RecorderProvider`` that drops everything on the floor."""

    name = "null"
    enabled = False

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self.enabled = False  # always; this provider exists to be off

    async def teardown(self) -> None:
        return None

    async def write_audio(self, frame: AudioFrame) -> None:
        return None

    async def write_video(self, frame: VideoFrame) -> None:
        return None

    async def write_event(self, event: ConversationEvent) -> None:
        return None

    async def rotate(self) -> Segment:
        return Segment(
            started_at=datetime.utcnow(),
            duration_s=0.0,
            audio_path=None,
            video_path=None,
            transcript_path=None,
            bytes_on_disk=0,
        )

    async def pause(self) -> None:
        return None

    async def resume(self) -> None:
        return None

    def list_segments(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[Segment]:
        return []


register_provider("recorder", "null", NullRecorder)


_: Optional[RecorderProvider] = None  # type: ignore[assignment]


__all__ = ["NullRecorder"]
