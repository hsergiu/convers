"""STT provider contract — see `MODULARIZATION_PLAN.md` §3.2 and §13.5."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Protocol, runtime_checkable

import numpy as np

from voice_agent.contracts.types import Partial, Transcript


@runtime_checkable
class STTProvider(Protocol):
    """Speech-to-text.

    ``transcribe`` is the synchronous-friendly path (called once per
    finalised utterance). ``stream`` is the streaming path; providers that
    don't support streaming should set ``streaming=False`` and raise
    ``NotImplementedError`` — the orchestrator checks the flag first.

    Note on ``stream`` shape: the method is a *sync factory that returns an
    async iterator*, NOT an ``async def`` (which would return a coroutine
    yielding an async iterator). Plug-in authors should write
    ``def stream(self, audio_iter): ...`` returning an async generator —
    consumers do ``async for partial in provider.stream(audio_iter):``.
    """

    name: str
    sample_rate: int
    streaming: bool

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def transcribe(self, audio: np.ndarray) -> Transcript: ...

    def stream(self, audio_iter: AsyncIterator[np.ndarray]) -> AsyncIterator[Partial]: ...

    async def teardown(self) -> None: ...


__all__ = ["STTProvider"]
