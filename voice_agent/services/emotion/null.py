"""No-op voice-emotion provider — used when emotion detection is disabled."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np

from voice_agent.contracts.emotion import VoiceEmotionProvider
from voice_agent.contracts.types import EmotionResult
from voice_agent.registry import register_provider


class NullEmotionProvider:
    name = "null"
    labels = ["unknown"]

    def __init__(self) -> None:
        self._latest: Optional[EmotionResult] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return None

    async def teardown(self) -> None:
        return None

    async def detect(self, utterance_audio: np.ndarray, sample_rate: int) -> EmotionResult:
        return EmotionResult(label="unknown", intensity=0.0, distribution={})

    def stream(
        self,
        audio_iter: AsyncIterator[np.ndarray],
        sample_rate: int,
    ) -> AsyncIterator[EmotionResult]:
        async def gen():
            return
            yield  # type: ignore[unreachable]
        return gen()

    def latest(self) -> Optional[EmotionResult]:
        return self._latest


register_provider("emotion", "null", NullEmotionProvider)


_: Optional[VoiceEmotionProvider] = None  # type: ignore[assignment]


__all__ = ["NullEmotionProvider"]
