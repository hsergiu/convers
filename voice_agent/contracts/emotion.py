"""Voice-emotion contract — see `MODULARIZATION_PLAN.md` §3.7.

The non-blocking pattern in §12.5.4 is the load-bearing piece: the
provider runs in parallel with STT/LLM/TTS and never gates the current
turn. Two surfaces:

* ``detect(utterance_audio)`` — async, the heavy path.
* ``latest()`` — sync snapshot, cheap, lock-free read of the most
  recently published result. ``Brain`` reads this when composing each
  turn's prompt and never awaits.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

from voice_agent.contracts.types import EmotionResult


@runtime_checkable
class VoiceEmotionProvider(Protocol):
    """Per-utterance + optional streaming voice-emotion classifier."""

    name: str
    labels: List[str]

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def detect(self, utterance_audio: np.ndarray, sample_rate: int) -> EmotionResult: ...

    def stream(
        self,
        audio_iter: AsyncIterator[np.ndarray],
        sample_rate: int,
    ) -> AsyncIterator[EmotionResult]: ...

    def latest(self) -> Optional[EmotionResult]:
        """Most recent published result (lock-free snapshot)."""

    async def teardown(self) -> None: ...


__all__ = ["VoiceEmotionProvider"]
