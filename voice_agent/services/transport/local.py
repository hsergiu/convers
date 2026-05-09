"""Local audio transport.

Wraps the existing Rust ``audio_processor.AudioBuffer`` (CPAL-backed) when
available, falling back to ``sounddevice`` for environments without the
Rust extension. Exposes the §11.7 ``TransportProvider`` contract — capture
yields ``AudioFrame``s, playback consumes ``AudioChunk``s.

Phase 1 keeps this transport audio-only (``video_in=False``); the camera
path lands in Phase 6 alongside the Vision module.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, AsyncIterator, Dict, Optional

import numpy as np

from voice_agent.contracts.transport import (
    TransportCapabilities,
    TransportProvider,
)
from voice_agent.contracts.types import AudioChunk, AudioFrame, VideoFrame
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)

_FORCE_PYTHON = os.getenv("VOICE_AGENT_FORCE_PYTHON_AUDIO", "").lower() in {"1", "true", "yes"}


def _try_import_rust_audio() -> Any:
    if _FORCE_PYTHON:
        return None
    try:
        import audio_processor  # type: ignore

        return audio_processor
    except ImportError:
        return None


class LocalAudioTransport:
    """Mic + speaker on the host machine."""

    name = "local"
    capabilities = TransportCapabilities(audio_in=True, audio_out=True)

    def __init__(self) -> None:
        self._sample_rate: int = 16000
        self._chunk_size: int = 1600
        self._rust: Any = None
        self._buffer: Any = None  # AudioBuffer instance
        self._stop_event: Optional[asyncio.Event] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        """Record configuration only — Rust bring-up happens in ``bring_up``.

        The Rust ``AudioBuffer`` is ``#[pyclass(unsendable)]`` (per CPAL's
        ``Stream`` not being ``Send``); pyo3 enforces single-threaded
        ownership at runtime. Constructing the buffer here would tie it to
        whichever thread runs the asyncio loop, but the streaming
        conversation loop in ``HybridVoiceAgent`` calls ``record_chunk`` /
        ``play_audio`` from the main thread. To avoid an
        "unsendable" runtime error, the agent calls :meth:`bring_up`
        from the main thread *before* starting the background asyncio loop.
        """

        self._sample_rate = int(cfg.get("sample_rate", 16000))
        chunk_duration = float(cfg.get("chunk_duration", 0.1))
        self._chunk_size = int(self._sample_rate * chunk_duration)
        self._stop_event = asyncio.Event()
        # ``bring_up`` may have already run from the main thread; if it
        # hasn't, leave the buffer ``None`` and rely on the sounddevice
        # fallback path until something explicitly calls bring_up.

    def bring_up(self) -> None:
        """Construct the Rust ``AudioBuffer`` on the *current* thread.

        Must be called from the same thread that will subsequently invoke
        ``record_chunk`` / ``play_audio`` (the streaming-loop / main
        thread). Safe to call multiple times.
        """

        if self._buffer is not None:
            return

        self._rust = _try_import_rust_audio()
        if self._rust is not None:
            self._buffer = self._rust.AudioBuffer(self._sample_rate, self._chunk_size)
            self._buffer.start_stream()
            LOGGER.info(
                "🦀 LocalAudioTransport using Rust AudioBuffer (sr=%d, chunk=%d)",
                self._sample_rate,
                self._chunk_size,
            )
            return

        try:
            import sounddevice  # type: ignore # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Neither the Rust audio extension nor sounddevice is available"
            ) from exc
        LOGGER.info(
            "🐍 LocalAudioTransport using sounddevice fallback (sr=%d, chunk=%d)",
            self._sample_rate,
            self._chunk_size,
        )

    async def teardown(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._buffer is not None:
            try:
                self._buffer.stop_stream()
            except Exception:  # pragma: no cover - shutdown path
                LOGGER.debug("Rust audio stream stop failed", exc_info=True)
            self._buffer = None

    # --- Capture -----------------------------------------------------------

    def audio_in(self) -> AsyncIterator[AudioFrame]:
        return self._audio_in_impl()

    async def _audio_in_impl(self) -> AsyncIterator[AudioFrame]:
        loop = asyncio.get_running_loop()
        assert self._stop_event is not None, "setup() was not awaited"

        while not self._stop_event.is_set():
            samples = await loop.run_in_executor(None, self._capture_chunk)
            if samples is None:
                continue
            yield AudioFrame(
                samples=samples,
                sample_rate=self._sample_rate,
                timestamp=time.time(),
            )

    def _capture_chunk(self) -> Optional[np.ndarray]:
        if self._buffer is not None:
            try:
                chunk = self._buffer.record_chunk()
                processed = self._buffer.preprocess_for_vad(chunk)
                return np.asarray(processed, dtype=np.float32)
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("Rust audio capture failed: %s", exc)
                return None

        try:
            import sounddevice as sd  # type: ignore

            audio = sd.rec(
                self._chunk_size,
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
            )
            sd.wait()
            return np.asarray(audio).squeeze()
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("sounddevice capture failed: %s", exc)
            return None

    # --- Video -------------------------------------------------------------

    def video_in(self) -> AsyncIterator[VideoFrame]:
        return self._video_in_impl()

    async def _video_in_impl(self) -> AsyncIterator[VideoFrame]:
        # Phase 1: video is wired in Phase 6 — yield-then-return-empty so
        # this stays an async-generator function (the consumer side does
        # ``async for`` and just sees zero frames).
        if False:  # pragma: no cover
            yield  # type: ignore[unreachable]
        return

    # --- Playback ----------------------------------------------------------

    async def audio_out(self, audio_iter: AsyncIterator[AudioChunk]) -> None:
        async for chunk in audio_iter:
            await self._play_chunk(chunk)

    async def play_chunk(self, chunk: AudioChunk) -> None:
        """Public helper used by the orchestrator when streaming a single chunk."""

        await self._play_chunk(chunk)

    async def _play_chunk(self, chunk: AudioChunk) -> None:
        loop = asyncio.get_running_loop()
        if self._buffer is not None:
            await loop.run_in_executor(
                None,
                lambda: self._buffer.play_audio(chunk.samples, chunk.sample_rate),
            )
            return

        try:
            import sounddevice as sd  # type: ignore

            await loop.run_in_executor(
                None,
                lambda: sd.play(chunk.samples, chunk.sample_rate, blocking=True),
            )
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("sounddevice playback failed: %s", exc)

    # --- Bridging helpers for the existing sync agent ----------------------

    def raw_buffer(self) -> Any:
        """Expose the underlying ``AudioBuffer`` for the sync streaming loop.

        The Phase 2 async refactor will replace direct buffer access with
        ``audio_in()`` consumption; until then ``agent.py`` keeps the
        existing energy-tracking / segmentation logic and pulls chunks via
        the transport.
        """

        return self._buffer

    def is_rust_available(self) -> bool:
        return self._buffer is not None


register_provider("transport", "local", LocalAudioTransport)


_: Optional[TransportProvider] = None  # type: ignore[assignment]


__all__ = ["LocalAudioTransport"]
