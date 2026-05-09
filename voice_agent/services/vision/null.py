"""No-op VisionAnalyzer — used when vision is disabled (the default)."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

from voice_agent.contracts.types import VideoFrame, VisualEvent
from voice_agent.contracts.vision import VisionAnalyzer
from voice_agent.registry import register_provider


class NullVisionAnalyzer:
    name = "null"
    fps_required = 0.0
    modes: List[str] = []

    def __init__(self) -> None:
        self._latest: Optional[VisualEvent] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return None

    async def teardown(self) -> None:
        return None

    def stream(
        self,
        frames: AsyncIterator[VideoFrame],
    ) -> AsyncIterator[VisualEvent]:
        async def gen():
            return
            yield  # type: ignore[unreachable]
        return gen()

    async def analyze_keyframe(self, frame: VideoFrame) -> VisualEvent:
        return VisualEvent(kind="presence", payload={"present": False}, timestamp=frame.timestamp)

    def latest(self) -> Optional[VisualEvent]:
        return self._latest


register_provider("vision", "null", NullVisionAnalyzer)


_: Optional[VisionAnalyzer] = None  # type: ignore[assignment]


__all__ = ["NullVisionAnalyzer"]
