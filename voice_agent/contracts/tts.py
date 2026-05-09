"""TTS provider contract — see `MODULARIZATION_PLAN.md` §3.3."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Protocol, runtime_checkable

from voice_agent.contracts.types import AudioChunk


@runtime_checkable
class TTSProvider(Protocol):
    """Text-to-speech.

    ``synth`` returns the entire utterance as one buffer (used by the v1
    blocking loop). ``synth_stream`` accepts a stream of text fragments
    (typically sentence-bounded — see §14.2 caveats) and yields audio
    chunks; this is the path Phase 4 of the plan turns on.
    """

    name: str
    streaming: bool
    sample_rate: int

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def synth(self, text: str) -> AudioChunk: ...

    def synth_stream(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]: ...

    async def synth_to_file(self, text: str, file_path: str) -> None: ...

    async def teardown(self) -> None: ...


__all__ = ["TTSProvider"]
