"""TTS playback state machine.

Owns the ``_tts_playing`` flag and its transitions. The flag is
load-bearing for two §3 invariants:

* Invariant B (barge-in cancellation chain) — the listen loop sets
  ``_tts_playing = False`` to make the streaming consumer drop
  in-flight chunks instead of replaying onto a cleared buffer.
* Invariant C (``_update_tts_state`` must not preempt streaming) —
  the early-return when ``_stream_future`` is in flight prevents
  premature ``_finish_tts_playback("completed")`` from flipping
  ``_tts_playing`` False before any chunk has reached the browser.

Both ``_start_tts_playback`` and ``_finish_tts_playback`` mutate
``_tts_playing``, audio-buffer state, and pygame mixer state. With
streaming dispatched to a worker thread, the listen loop can call
``_finish_tts_playback("interrupt")`` while the worker is calling
``_finish_tts_playback("completed")`` — the agent's re-entrant
``_tts_lock`` resolves that race.

Latency note: pure state-machine code; no inner loops touch the
audio path. Running times are dominated by the lock acquire (µs).
The non-streaming ``_speak_via_*`` paths only fire when
``_streaming_supported()`` is False (no XTTS, etc.) and so are not
on the sub-2 s target path.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from voice_agent import events as events_bus

LOGGER = logging.getLogger(__name__)


class TTSStateMixin:
    """``_tts_playing`` lifecycle + the legacy non-streaming TTS paths.

    ``_tts_playing`` is now a property derived from the per-turn FSM
    (``self._turn_state.current is TurnState.SPEAKING``). The dozens
    of read sites scattered across ``streaming.py``, ``listen_loop.py``
    and this file keep working unchanged — same boolean semantics, same
    timing — but the source of truth is one well-defined place
    (``TurnStateMachine``) instead of an attribute mutated from two
    methods. Writes go through ``_turn_state.transition(...)``.
    """

    # Property below replaces the historical attribute. Read-only by
    # design — the only legitimate way to flip "TTS is playing" is to
    # call the FSM's ``transition``.
    @property
    def _tts_playing(self) -> bool:
        # Lazy attribute lookup: ``_turn_state`` may not exist on a
        # mock or partial test agent. Conservative default ("not
        # playing") preserves existing behavior for those harnesses.
        from voice_agent.orchestrator.turn_state import TurnState

        ts = getattr(self, "_turn_state", None)
        if ts is None:
            return False
        return ts.current is TurnState.SPEAKING

    def _speak_via_rust(self, text: str) -> None:
        self._start_tts_playback()
        events_bus.emit("server", "tts.synth_start", char_count=len(text or ""))
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                temp_path = Path(tmp_file.name)

            future = asyncio.run_coroutine_threadsafe(
                self.tts.synth_to_file(text=text, file_path=str(temp_path)), self._loop  # type: ignore[arg-type]
            )
            future.result()

            import soundfile as sf  # type: ignore

            audio_data, sample_rate = sf.read(temp_path, dtype="float32")
            try:
                if audio_data.ndim > 1:
                    audio_data = np.mean(audio_data, axis=1)
                audio_array = np.asarray(audio_data, dtype=np.float32)
                playback_rate = int(sample_rate)
                duration_s = float(len(audio_array)) / playback_rate if playback_rate else 0.0
                events_bus.emit(
                    "server", "tts.synth_done",
                    duration_s=duration_s, sample_rate=playback_rate,
                )
                self.audio_buffer.play_audio(audio_array, playback_rate)
                events_bus.emit(
                    "server", "tts.queued",
                    duration_s=duration_s, sample_rate=playback_rate,
                )
                LOGGER.info(
                    "🦀 Rust TTS queued %.2fs of audio",
                    duration_s,
                )
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception as exc:
            LOGGER.error("❌ Rust speech playback failed: %s", exc)
            self._finish_tts_playback(reason="error")
            self._speak_via_python(text)

    def _speak_via_python(self, text: str) -> None:
        self._start_tts_playback()
        failure = False
        try:
            temp_path = Path("temp_speech.wav")
            future = asyncio.run_coroutine_threadsafe(
                self.tts.synth_to_file(text=text, file_path=str(temp_path)), self._loop  # type: ignore[arg-type]
            )
            future.result()
            import pygame  # type: ignore

            pygame.mixer.music.load(str(temp_path))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            LOGGER.info("🐍 Python TTS playback complete")
        except Exception as exc:
            LOGGER.error("❌ Python speech failed: %s", exc)
            failure = True
        finally:
            reason = "error" if failure else "completed"
            self._finish_tts_playback(reason=reason)

    def _speak_async(self, text: str) -> None:
        if not text:
            return
        if self.tts_executor is None:
            if self.rust_available:
                self._speak_via_rust(text)
            else:
                self._speak_via_python(text)
            return

        def task() -> None:
            if self.rust_available:
                self._speak_via_rust(text)
            else:
                self._speak_via_python(text)

        # Submit fire-and-forget. The future itself is unused — the
        # listen loop tracks playback state via ``_tts_playing`` and
        # ``audio_buffer.is_playback_active()``, not via the executor.
        self.tts_executor.submit(task)

    def _update_tts_state(self) -> None:
        if not self._tts_playing or self.audio_buffer is None:
            return
        # When a streaming response is in flight, the worker thread owns
        # the playback lifecycle. There's a 1+ second gap between
        # ``_start_tts_playback`` (sets ``_tts_playing=True``) and the
        # first ``play_audio`` (which extends ``_playback_end_wall``) —
        # during that window ``is_playback_active()`` correctly reports
        # False, but synthesis is still in flight. Calling
        # ``_finish_tts_playback("completed")`` here would then flip
        # ``_tts_playing`` to False, and the consumer's
        # ``if not self._tts_playing: continue`` guard would drop every
        # chunk the producer puts on the queue. Result: agent generates
        # audio but never sends it. Skip — the worker's finally will
        # call ``_finish_tts_playback`` when synthesis actually ends.
        if self._stream_future is not None and not self._stream_future.done():
            return
        try:
            active = self.audio_buffer.is_playback_active()
        except Exception:  # pragma: no cover
            LOGGER.debug("⚠️ Failed to poll playback state", exc_info=True)
            active = False
        if not active:
            self._finish_tts_playback(reason="completed")

    def _start_tts_playback(self) -> None:
        # Both this and ``_finish_tts_playback`` are reachable from the
        # listen-loop thread (barge-in path) AND from the streaming
        # worker thread (consumer finally). Re-entrant lock so the
        # ``_finish_tts_playback("pre_tts")`` re-entry below works.
        with self._tts_lock:
            if self._tts_playing:
                self._finish_tts_playback(reason="pre_tts")
            else:
                # Fresh TTS start: snapshot current ambient so the
                # post-TTS flush can restore it. In the back-to-back
                # case the existing snapshot (taken at the prior fresh
                # start) is the only clean value we have — keep it.
                self._pre_tts_ambient = (
                    self._ambient_energy
                    if self._ambient_energy is not None
                    else self.energy_threshold
                )
            if self.audio_buffer is not None:
                try:
                    self.audio_buffer.stop_playback()
                except Exception:
                    LOGGER.debug("⚠️ Failed to stop playback before TTS", exc_info=True)
                try:
                    self.audio_buffer.clear_buffer()
                except Exception:
                    LOGGER.debug("⚠️ Failed to clear buffer before TTS playback", exc_info=True)
            # FSM-derived ``_tts_playing``: SPEAKING is the truthy state.
            # Permissive adjacency means this works regardless of the
            # current state (e.g. fresh start from IDLE, restart from
            # BARGED). Self-transition is silent — re-entry from
            # ``_finish_tts_playback("pre_tts")`` above already moved
            # us through IDLE on its way back here.
            from voice_agent.orchestrator.turn_state import TurnState

            self._turn_state.transition(TurnState.SPEAKING, reason="start")

    def _finish_tts_playback(self, *, reason: str = "completed") -> None:
        from voice_agent.orchestrator.turn_state import TurnState

        with self._tts_lock:
            if not self._tts_playing:
                return
            if reason == "interrupt":
                # Cancel the in-flight LLM stream (if any) so the model stops
                # generating tokens we'll never play. Idempotent — does nothing
                # if no stream is active.
                self._cancel_streaming_if_active()
                # BARGED is observable on the bus so subscribers (turn
                # timing, idle scheduler) distinguish interrupted turns
                # from clean completions. ``_tts_playing`` reads False
                # the moment we leave SPEAKING — same timing as the
                # legacy ``_tts_playing = False`` flag clear.
                self._turn_state.transition(TurnState.BARGED, reason=reason)
            self._turn_state.transition(TurnState.IDLE, reason=reason)
            if self.audio_buffer is not None:
                try:
                    self.audio_buffer.stop_playback()
                except Exception:
                    LOGGER.debug("⚠️ Failed to stop playback", exc_info=True)
                try:
                    self.audio_buffer.clear_buffer()
                except Exception:
                    LOGGER.debug("⚠️ Failed to clear buffer after TTS playback", exc_info=True)
            if not self.rust_available:
                try:
                    import pygame  # type: ignore

                    if pygame.mixer.get_init():
                        pygame.mixer.music.stop()
                except Exception:
                    LOGGER.debug("⚠️ Failed to stop fallback audio", exc_info=True)

            if reason in {"completed", "error", "shutdown", "pre_tts"}:
                self._pending_tts_flush = True


__all__ = ["TTSStateMixin"]
