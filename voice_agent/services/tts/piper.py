"""Piper TTS provider — the recommended streaming default per §3.3 / §16.9.

Piper is the right v1 default: tiny (~80 MB per voice), MIT, runs on CPU,
and ships a Romanian voice (``ro_RO-mihai-medium``) plus dozens of others.
Streaming is real (chunk-by-chunk PCM) — the §16.9 Phase 3 "first audible
word in ~700–900 ms" target depends on it.

The Python ``piper-tts`` package has had two API shapes; this provider
detects which one is installed at setup time:

* **Modern** (``piper-tts >= 1.3``): ``PiperVoice.synthesize(text)`` yields
  ``AudioChunk``-like objects with ``audio_int16_bytes`` / ``audio_float_array``
  and a ``sample_rate`` attribute.
* **Legacy** (``piper-tts < 1.3``): ``PiperVoice.synthesize_stream_raw(text)``
  yields raw int16 PCM bytes; sample rate lives on ``voice.config.sample_rate``.

Both paths route through :meth:`synth_stream`, which feeds a sentence-iter
into the underlying voice and yields :class:`AudioChunk`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Optional

import numpy as np

from voice_agent.contracts.tts import TTSProvider
from voice_agent.contracts.types import AudioChunk
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class PiperTTSProvider:
    """``TTSProvider`` backed by ``piper-tts``."""

    name = "piper"
    streaming = True
    sample_rate = 22050

    def __init__(self) -> None:
        self._voice: Any = None
        self._mode: str = "modern"  # or "legacy"

    async def setup(self, cfg: dict) -> None:
        try:
            from piper import PiperVoice  # type: ignore
        except ImportError as exc:
            raise RuntimeError("piper-tts is not installed") from exc

        voice_path = cfg.get("voice_path") or cfg.get("model_path")
        if not voice_path:
            raise RuntimeError(
                "Piper requires `voice_path` (path to a .onnx voice file). "
                "Download a voice from https://github.com/rhasspy/piper/blob/master/VOICES.md"
            )
        config_path = cfg.get("config_path")  # optional, defaults to <voice>.json

        loop = asyncio.get_running_loop()

        def _load() -> Any:
            if config_path:
                return PiperVoice.load(voice_path, config_path=config_path)
            return PiperVoice.load(voice_path)

        self._voice = await loop.run_in_executor(None, _load)

        if hasattr(self._voice, "synthesize_stream_raw"):
            self._mode = "legacy"
            self.sample_rate = int(getattr(self._voice.config, "sample_rate", 22050))
        else:
            self._mode = "modern"
            self.sample_rate = int(_modern_sample_rate(self._voice))

        LOGGER.info(
            "🎤 Piper ready (voice=%s, mode=%s, sr=%d)",
            voice_path,
            self._mode,
            self.sample_rate,
        )

    async def teardown(self) -> None:
        self._voice = None

    # --- Synthesis -------------------------------------------------------

    async def synth(self, text: str) -> AudioChunk:
        if not text.strip():
            return AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)
        if self._voice is None:
            raise RuntimeError("PiperTTSProvider.setup() was not awaited")

        chunks: list[np.ndarray] = []
        async for chunk in self._render_one(text):
            chunks.append(chunk.samples)
        if not chunks:
            return AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)
        return AudioChunk(samples=np.concatenate(chunks), sample_rate=self.sample_rate)

    def synth_stream(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        return self._stream_impl(text_iter)

    async def _stream_impl(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        async for sentence in text_iter:
            if not sentence:
                continue
            async for chunk in self._render_one(sentence):
                yield chunk

    async def synth_to_file(self, text: str, file_path: str) -> None:
        chunk = await self.synth(text)
        if chunk.samples.size == 0:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_wav, file_path, chunk)

    # --- Internals -------------------------------------------------------

    async def _render_one(self, sentence: str) -> AsyncIterator[AudioChunk]:
        """Yield audio chunks one-at-a-time from Piper's underlying generator.

        Calling ``list(self._voice.synthesize(sentence))`` would drain the
        whole sentence in the executor before the first ``yield`` — that
        defeats the §16.9 first-audible-chunk latency target. Instead we
        keep the generator alive in the executor and pull each chunk with
        a separate ``run_in_executor(next, ...)`` call so the *first* chunk
        reaches the consumer as soon as Piper produces it.
        """

        loop = asyncio.get_running_loop()
        sentinel = object()

        if self._mode == "legacy":
            gen = await loop.run_in_executor(
                None, lambda: iter(self._voice.synthesize_stream_raw(sentence))
            )
            while True:
                raw = await loop.run_in_executor(None, next, gen, sentinel)
                if raw is sentinel:
                    return
                samples = (
                    np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                )
                yield AudioChunk(samples=samples, sample_rate=self.sample_rate)

        # Modern: same pattern, modern chunk type.
        gen = await loop.run_in_executor(
            None, lambda: iter(self._voice.synthesize(sentence))
        )
        while True:
            piper_chunk = await loop.run_in_executor(None, next, gen, sentinel)
            if piper_chunk is sentinel:
                return
            samples = _modern_chunk_to_float32(piper_chunk)
            if samples.size == 0:
                continue
            yield AudioChunk(samples=samples, sample_rate=self.sample_rate)


def _modern_sample_rate(voice: Any) -> int:
    sr = getattr(voice, "sample_rate", None)
    if isinstance(sr, int):
        return sr
    cfg = getattr(voice, "config", None)
    if cfg is not None and hasattr(cfg, "sample_rate"):
        return int(cfg.sample_rate)
    return 22050


def _modern_chunk_to_float32(chunk: Any) -> np.ndarray:
    # Modern PiperAudioChunk has either ``audio_float_array`` or
    # ``audio_int16_bytes``; use whichever is present.
    if hasattr(chunk, "audio_float_array"):
        arr = np.asarray(chunk.audio_float_array, dtype=np.float32)
        return arr
    if hasattr(chunk, "audio_int16_bytes"):
        return np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if hasattr(chunk, "audio_int16_array"):
        return np.asarray(chunk.audio_int16_array, dtype=np.int16).astype(np.float32) / 32768.0
    return np.asarray(chunk, dtype=np.float32)


def _write_wav(file_path: str, chunk: AudioChunk) -> None:
    import wave

    pcm = np.clip(chunk.samples, -1.0, 1.0)
    pcm_int16 = (pcm * 32767.0).astype(np.int16, copy=False)
    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(chunk.sample_rate)
        wf.writeframes(pcm_int16.tobytes())


register_provider("tts", "piper", PiperTTSProvider)


_: Optional[TTSProvider] = None  # type: ignore[assignment]


__all__ = ["PiperTTSProvider"]
