"""Audio-buffer contract — the surface the agent uses to read mic chunks
and queue TTS playback.

Until this file existed, the agent talked to three different buffer
implementations (Rust ``audio_processor.AudioBuffer``, the browser
transport's ``_BrowserAudioBuffer``, and the sounddevice fallback) by
duck-typing. Several §3 / §4 invariants in ``AGENT_INTERNALS.md``
depend on every implementation having the right surface; the
"WebSocket drop hung the streaming worker for 120 s" scar in §12 was
exactly an ``is_playback_active``-related bug that surfaced because no
declared contract bound the implementations together.

The Protocol is **runtime-checkable** so a future buffer implementation
can be validated at boot, but conformance is opt-in at the call site —
the agent still uses ``getattr`` defaults for the optional members
(``play_audio_thread_safe``) so a minimal external buffer doesn't have
to set the marker.

Latency note: this file is types-only. No latency impact.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class AudioBuffer(Protocol):
    """Synchronous, buffer-shaped surface the agent's listen loop uses.

    Implementations may live on a single thread (e.g. the Rust
    ``#[pyclass(unsendable)]`` CPAL buffer — must be used from its
    owner thread) or on any thread (e.g. the browser transport's
    queue-backed Python buffer).

    **Thread-safety marker is duck-typed, not in the Protocol.** Buffers
    advertise per-thread safety via a ``play_audio_thread_safe = True``
    class attribute, read by ``HybridVoiceAgent._audio_buffer_thread_safe``
    via ``getattr(buf, "play_audio_thread_safe", False)``. Putting the
    attribute on the Protocol would force every implementation to set
    it explicitly (the Rust ``audio_processor.AudioBuffer`` would have
    to define a ``False`` attribute) AND would make
    ``isinstance(rust_buf, AudioBuffer)`` return False today, since the
    Rust class doesn't expose the marker. Keeping it duck-typed means
    ``isinstance`` checks the *method surface* — which both the Rust
    and browser buffers satisfy — and the marker stays an opt-in
    declaration that "yes, this buffer is safe for worker-thread play".
    """

    def record_chunk(self) -> np.ndarray:
        """Block until a mic chunk is available; return float32 mono PCM."""
        ...

    def preprocess_for_vad(self, chunk: np.ndarray) -> np.ndarray:
        """Light preprocessing (high-pass / normalize) for the VAD path.

        May be a no-op (browser transport relies on platform AEC/AGC).
        Must accept the same shape ``record_chunk`` returns.
        """
        ...

    def play_audio(self, samples: Any, sample_rate: int) -> None:
        """Queue audio for playback. Non-blocking on the buffer side; the
        actual playout happens asynchronously (CPAL stream / WebSocket pump)."""
        ...

    def is_playback_active(self) -> bool:
        """``True`` while audio queued via :meth:`play_audio` has not
        finished playing in the browser / speaker.

        The agent's streaming worker polls this to decide when it can
        call ``_finish_tts_playback`` without truncating the tail —
        see ``AGENT_INTERNALS.md`` §4. Implementations that can't
        observe playout end (sounddevice fallback) should return
        ``False`` once their internal queue is drained.
        """
        ...

    def stop_playback(self) -> None:
        """Drop any queued playback audio and signal the device/peer to
        halt. Called on barge-in. Must be idempotent."""
        ...

    def clear_buffer(self) -> None:
        """Drop any queued mic + playback audio. Used at TTS start to
        prevent pre-playback ambient frames from tripping barge-in
        detection. Must be idempotent."""
        ...


__all__ = ["AudioBuffer"]
