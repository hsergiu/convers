"""Vision contract — see `MODULARIZATION_PLAN.md` §3.8 / §16.2.

Two complementary cadences in v1:

* **Specialist** (MediaPipe) — runs continuously at ~10 Hz, emits
  structured ``VisualEvent``s (``gesture`` / ``face_emotion`` / ``gaze`` /
  ``presence`` / ``attention``). Cheap, CPU-only.
* **VLM scene** (Qwen2.5-VL or remote) — fires on EOU, emits a single
  rich free-text ``visual.scene`` event off the critical path of the
  current turn (per §12.5.4) and is consumed by turn N+1.

Both share this Protocol with two "modes": ``stream`` for the specialist
loop, ``analyze_keyframe`` for the VLM. A single concrete provider may
implement only one of the two — the orchestrator checks the
``modes`` attribute and wires only what's offered.

Per §3.8 / §16.2 / §16.4 the privacy floor is mandatory:
``vision.enabled`` must default to ``False`` and concrete providers
should refuse to start their cameras unless explicitly opted-in.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable

from voice_agent.contracts.types import VideoFrame, VisualEvent


@runtime_checkable
class VisionAnalyzer(Protocol):
    """Common surface for both specialist and VLM-keyframe vision modules."""

    name: str
    fps_required: float
    modes: List[str]  # subset of {"stream", "keyframe"}

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    def stream(
        self,
        frames: AsyncIterator[VideoFrame],
    ) -> AsyncIterator[VisualEvent]: ...

    async def analyze_keyframe(self, frame: VideoFrame) -> VisualEvent: ...

    def latest(self) -> Optional[VisualEvent]:
        """Most recent published event (lock-free snapshot, like emotion)."""


__all__ = ["VisionAnalyzer"]
