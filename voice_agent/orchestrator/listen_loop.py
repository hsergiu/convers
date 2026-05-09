"""Mic listen loop, energy-based VAD, EOU finalisation, and barge-in.

The listen loop is the §3 Invariant A path: it MUST keep polling
``record_chunk`` while the agent is speaking so the user can
interrupt. Every cycle spent here is a cycle not spent on the
streaming worker.

Two end-of-utterance modes are supported:

* ``"energy"`` (default) — finalise after
  ``silence_timeout + post_speech_grace`` of below-threshold audio.
  Robust to noisy rooms; slow (≈ 0.9 s tail).
* ``"silero"`` (opt-in via ``agent.eou_provider`` in models.json) —
  poll the loaded Silero VAD on each chunk and finalise after
  ``eou_hangover_s`` (default 0.3 s) of consecutive non-speech
  predictions. Saves ~400-600 ms of perceived turn latency on a
  typical room. The barge-in branch (during-TTS) **stays on energy**
  — Silero would need separate tuning to suppress self-bargeins.

Latency note: the loop's per-iteration cost is dominated by
``record_chunk`` (blocking). The energy path adds ~µs of numpy.
The Silero path adds ~1-3 ms per chunk on CPU; at 10 Hz that's
≤ 3 % loop overhead — well within the 100 ms chunk slack.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import List, Optional

import numpy as np

from voice_agent import events as events_bus

LOGGER = logging.getLogger(__name__)


class ListenLoopMixin:
    """Mic capture, VAD, EOU finalisation, barge-in detection."""

    def _process_text(self, text: str, *, log_user: bool = True) -> bool:
        if log_user:
            self._register_user_message(text)
        # Reset per-turn tool budgets (e.g., web_search 3-call cap). The
        # registry fans out to each handler that exposes ``begin_turn``;
        # tools without it pass through. Done before the goodbye-shortcut
        # so a goodbye turn doesn't leave the next turn's counter dirty.
        if self._tools_enabled and self.tools is not None:
            self.tools.begin_turn()
        lower_text = text.lower()
        if any(cmd in lower_text for cmd in ("exit", "quit", "goodbye", "stop")):
            LOGGER.info("👋 Goodbye!")
            self._speak_async("Goodbye!")
            self.memory.add_assistant("Goodbye!")
            self._persist_turn("assistant", "Goodbye!")
            return True

        # Streaming path: lower latency to first audio. Falls back to the
        # batched path if the configured TTS doesn't stream.
        #
        # When the audio buffer is thread-safe (browser transport),
        # dispatch the streaming consumer onto a worker thread so this
        # listen-loop thread keeps polling ``record_chunk`` and can fire
        # barge-in detection in ``_run_streaming_loop`` mid-response.
        # **Without this, the listen loop blocks for the entire response
        # duration and barge-in cannot fire** — a hard violation of the
        # project's "user must be able to interrupt the agent" rule.
        #
        # The Rust ``AudioBuffer`` is ``#[pyclass(unsendable)]`` and
        # can't be touched from a worker; for that path we still run
        # inline (barge-in is degraded; tracked separately).
        #
        # In both streaming sub-paths the producer
        # (``_stream_response_async``) handles its own dedup tracking,
        # working-memory append, persistence, graph extraction, and
        # `🤖 AI:` logging — so the dedup/log block below is
        # non-streaming-only.
        if self._streaming_supported():
            if self._audio_buffer_thread_safe():
                worker = threading.Thread(
                    target=self._stream_response,
                    args=(text,),
                    name="streaming-response",
                    daemon=True,
                )
                # Track so shutdown can join the worker before tearing
                # down providers. ``_stream_response`` itself acquires
                # ``_stream_lock`` so concurrent workers serialize even
                # if multiple are alive at once (e.g. previous worker
                # still in its finally when the next utterance arrives).
                self._stream_worker = worker
                worker.start()
            else:
                self._stream_response(text)
            return False

        response = self._query_llm(text)
        if response:
            self._speak_async(response)

        if response:
            normalized = response.strip().lower()
            now = time.time()
            if (
                normalized
                and self._last_response_text == normalized
                and now - self._last_response_timestamp < self.duplicate_window
            ):
                LOGGER.info(
                    "🔁 Skipping duplicate response (%.2fs window)",
                    now - self._last_response_timestamp,
                )
                return False
            self._last_response_text = normalized
            self._last_response_timestamp = now
            LOGGER.info("🤖 AI: %s", response)
            self._persist_assistant_response(response, user_text=text)
        return False

    def _audio_buffer_thread_safe(self) -> bool:
        """True if ``audio_buffer.play_audio`` is safe to call from a worker.

        Defaults to False (Rust ``AudioBuffer`` is unsendable). Buffer
        classes that are pure-Python (the browser transport's
        ``_BrowserAudioBuffer``) advertise the capability via a
        ``play_audio_thread_safe = True`` class attribute. Used to
        decide whether the streaming consumer can run off the listen
        loop so barge-in detection keeps polling.
        """

        return bool(getattr(self.audio_buffer, "play_audio_thread_safe", False))

    def _register_user_message(self, text: str) -> None:
        LOGGER.info("👤 You: %s", text)
        self.memory.add_user(text)
        self._persist_turn("user", text)

    def _handle_utterance(self, audio: np.ndarray) -> bool:
        if audio.size == 0:
            return False
        total_start = time.time()
        # Drive the per-turn FSM. INGESTING covers the time from
        # "we have a buffered utterance" through STT decode + duplicate
        # check — i.e. everything before the LLM stream actually starts.
        # IDLE is fired below on the no-text / duplicate paths so the
        # turn-timing tracker sees a clean turn boundary.
        from voice_agent.orchestrator.turn_state import TurnState

        self._turn_state.transition(TurnState.INGESTING, reason="utterance")

        # Speaker verification gate. Opt-in via config; default
        # ``provider=null + enabled=False`` short-circuits to True.
        # When a real verifier (ecapa) rejects the utterance, we
        # transition to IDLE BEFORE STT so the audio never reaches the
        # LLM, never enters memory, never triggers reflections.
        self._turn_state.transition(TurnState.VERIFYING, reason="speaker-check")
        if not self._verify_speaker_sync(audio):
            LOGGER.info("🛂 utterance rejected by speaker verification")
            self._turn_state.transition(
                TurnState.IDLE, reason="speaker-rejected"
            )
            return False

        # STT phase. Distinct from INGESTING so the timing tracker
        # reports STT decode wall-clock under ``transcribing_ms``.
        self._turn_state.transition(TurnState.TRANSCRIBING, reason="stt")
        text = self._transcribe_audio(audio)
        if not text:
            self._turn_state.transition(TurnState.IDLE, reason="empty-transcript")
            return False

        # Duplicate check BEFORE the side-effect dispatches (emotion +
        # vision). Doing the side-effects first burned compute /
        # captured frames for an utterance we knew we'd drop — that
        # was an order-of-operations slip in the original wiring.
        normalized = text.strip().lower()
        now = time.time()
        if (
            normalized
            and self._last_user_text == normalized
            and now - self._last_user_timestamp < self.duplicate_window
        ):
            LOGGER.info(
                "🔁 Skipping duplicate utterance (%.2fs window)",
                now - self._last_user_timestamp,
            )
            self._turn_state.transition(TurnState.IDLE, reason="duplicate")
            return False

        # Phase 5: kick off emotion detection in parallel. Per §12.5.4 the
        # current turn never waits — the result lands in time for turn N+1
        # and is read via ``self.emotion.latest()`` when composing the
        # next prompt. Fire-and-forget so an emotion failure can't break
        # the conversation.
        self._fire_emotion_detect(audio)
        # Phase 6: same pattern for vision — keyframe-on-EOU, off the
        # critical path for the current turn (see §12.5.4 / §16.2). Only
        # runs when the user explicitly opted in.
        self._fire_vision_keyframe()

        # FSM: leaving INGESTING (STT + dispatch decision complete),
        # entering DRAFTING (LLM/prompt-build phase). The streaming
        # worker fires SPEAKING from ``_start_tts_playback`` which
        # races against ``_stream_response_async`` reaching the LLM
        # call — without firing DRAFTING here (sync, on the listen
        # thread), DRAFTING would arrive AFTER SPEAKING on the bus
        # and the timing tracker would report ``drafting_ms ≈ 0``
        # while ``speaking_ms`` covers the whole LLM phase. Firing
        # synchronously here makes ``drafting_ms`` cover STT-end
        # through TTS-commit (LLM TTFT + prompt-build), which is
        # the actually-useful diagnostic.
        self._turn_state.transition(TurnState.DRAFTING, reason="dispatch")

        self._register_user_message(text)
        self._last_user_text = normalized
        self._last_user_timestamp = now

        should_stop = self._process_text(text, log_user=False)
        LOGGER.info("⚡ Turn time: %.3fs", time.time() - total_start)
        return should_stop

    def _verify_speaker_sync(self, audio: np.ndarray) -> bool:
        """Sync wrapper around the async speaker-verifier contract.

        Returns ``True`` (accept) when:
        - speaker verification is disabled in config (``cfg.speaker.enabled``
          is False), or
        - no speaker provider was loaded (defensive null check), or
        - the verifier itself returns True (target speaker confirmed),
          or returns conservatively-True on any internal error.

        Returns ``False`` only when a real verifier confidently rejects
        the audio. The contract is "conservative on uncertainty" —
        locking the user out of their own agent is a worse failure
        mode than letting through an occasional non-target utterance.

        **Latency caveat (known limitation)**: this call BLOCKS the
        listen-loop thread for the verifier's wall-clock duration
        (~50-80 ms typical for ECAPA on CPU). During the block,
        ``record_chunk`` polling is paused. The user's NEXT utterance
        could have its initial 50-80 ms of audio buffered/dropped if
        they speak immediately after the agent finished. Mitigation
        for a future PR: dispatch verification in parallel with STT,
        gate the LLM dispatch on the verifier result. Acceptable for
        v1 because verification only runs on the per-utterance
        boundary (post-EOU, pre-STT), not during TTS — so barge-in
        latency is not affected.
        """

        if not getattr(self, "_speaker_enabled", False):
            return True
        verifier = getattr(self, "speaker", None)
        if verifier is None:
            return True
        loop = self._loop
        if loop is None:
            return True
        future = asyncio.run_coroutine_threadsafe(
            verifier.is_target_speaker(audio, 16000), loop
        )
        try:
            return bool(future.result(timeout=2.0))
        except Exception:
            # Cancel the in-flight coroutine on timeout/error so it
            # doesn't keep running on the loop thread holding a
            # reference to the audio buffer + an executor slot. Under
            # sustained CPU pressure these would pile up.
            try:
                future.cancel()
            except Exception:  # pragma: no cover
                pass
            LOGGER.debug(
                "🛂 speaker verifier raised; passing through (conservative)",
                exc_info=True,
            )
            return True

    def _silero_eou_predict(self, vad_chunk: np.ndarray) -> Optional[bool]:
        """Sync VAD probe used by the Silero EOU path.

        Returns ``True`` if the trailing window is speech, ``False`` if
        not, or ``None`` if Silero isn't usable (model not loaded,
        torch missing, input too small) — caller falls back to energy.

        Hard contract from ``silero-vad``: input must be a ``torch.Tensor``
        of exactly 512 samples at 16 kHz (256 at 8 kHz). The library
        rejects numpy arrays with ``RuntimeError("Expected Tensor")`` and
        non-512 lengths with ``ValueError`` from inside its TorchScript
        graph. We slice the trailing window out of the agent's 1600-sample
        chunk (32 ms of audio out of every 100 ms tick) and wrap as a
        ``(window,)`` tensor before calling. Cost: ~1-3 ms / call on CPU.

        Called from the listen-loop thread up to ~10 Hz; the loop itself
        gates calls behind ``speaking or aggregator`` so long silences
        don't pay the cost. We reach past the ``VADProvider`` contract
        into ``self.vad._model`` because the provider's async ``is_speech``
        would force an event-loop bridge per frame and there's no
        non-Silero VAD in tree to plug differently.
        """

        vad = self.vad
        if vad is None:
            return None
        model = getattr(vad, "_model", None)
        if model is None:
            return None
        try:
            import torch  # type: ignore
        except ImportError:
            return None

        sr = int(getattr(vad, "sample_rate", self.sample_rate))
        # Silero's hard-coded windows. Anything else trips a ValueError
        # inside the TorchScript graph that surfaces as a noisy traceback.
        window = 512 if sr == 16000 else 256
        if vad_chunk.size < window:
            return None

        try:
            # Trailing window: react to the most recent audio. Silero is
            # stateful internally; feeding the *last* slice of each tick
            # means we sample 32 ms of audio every 100 ms, which the
            # 0.5 threshold + 300 ms hangover absorbs without trouble.
            frame = np.ascontiguousarray(vad_chunk[-window:], dtype=np.float32)
            tensor = torch.from_numpy(frame)
            prob = float(model(tensor, sr))
        except Exception:  # pragma: no cover - VAD model edge case
            LOGGER.debug("silero EOU probe failed", exc_info=True)
            return None
        return prob >= 0.5

    def _run_streaming_loop(self) -> None:
        aggregator: List[np.ndarray] = []
        speaking = False
        last_voice_time = 0.0
        utterance_samples = 0
        max_utterance_samples = int(self.sample_rate * self._MAX_UTTERANCE_S)
        min_utterance_samples = int(self.sample_rate * self.min_utterance_duration)
        interrupt_min_samples = int(self.sample_rate * self.interrupt_min_duration)
        interrupt_samples = 0
        finalization_timeout = self.silence_timeout + self.post_speech_grace
        # Silero EOU state — only consulted when the agent isn't speaking
        # (during-TTS still uses energy detection so self-barge-in
        # heuristics keep working). ``last_speech_time`` tracks the last
        # frame Silero classified as speech; ``eou_active`` flips on the
        # first speech frame and off on finalisation.
        use_silero_eou = self.eou_provider == "silero"
        eou_active = False
        last_speech_time = 0.0
        eou_hangover_s = self.eou_hangover_s

        LOGGER.info(
            "🎙️ Listening for speech... Press Ctrl+C to exit. (eou=%s)",
            self.eou_provider,
        )

        while True:
            chunk = self.audio_buffer.record_chunk()
            chunk_np = np.asarray(chunk, dtype=np.float32)

            try:
                vad_chunk = self.audio_buffer.preprocess_for_vad(chunk)
                vad_np = np.asarray(vad_chunk, dtype=np.float32)
            except Exception as exc:
                LOGGER.debug("VAD preprocessing failed (%s); falling back to raw chunk", exc)
                vad_np = chunk_np

            self._update_tts_state()

            if self._pending_tts_flush:
                aggregator.clear()
                utterance_samples = 0
                interrupt_samples = 0
                speaking = False
                last_voice_time = 0.0
                eou_active = False
                last_speech_time = 0.0
                self._ambient_energy = self._pre_tts_ambient
                self._pending_tts_flush = False
                continue

            if chunk_np.size == 0:
                continue

            # Recorder ingests *raw* mic frames (pre-VAD), which is what a
            # post-hoc reviewer wants — see §15.1 / §15.4. Cheap when the
            # recorder is the null provider or when ``record_audio_chunks``
            # is off (the early-out lives inside ``_capture_audio_frame``).
            self._capture_audio_frame(chunk_np)

            energy_raw = float(np.sqrt(np.mean(np.square(chunk_np))))
            now = time.time()

            if self._ambient_energy is None:
                self._ambient_energy = energy_raw
            elif not speaking or energy_raw <= self.energy_threshold:
                self._ambient_energy = (
                    (1.0 - self.ambient_alpha) * self._ambient_energy
                    + self.ambient_alpha * energy_raw
                )

            ambient_energy = self._ambient_energy if self._ambient_energy is not None else 0.0
            dynamic_threshold = max(self.energy_threshold, ambient_energy * self.energy_multiplier)

            if self._tts_playing:
                # During-TTS: barge-in detection. Stays on energy
                # detection — Silero would need separate tuning to
                # suppress self-barge-in (the agent's own voice
                # bleeding into the mic) and the project's hard rule
                # is that this branch must be reliable.
                if energy_raw > dynamic_threshold:
                    aggregator.append(chunk_np)
                    utterance_samples += chunk_np.size
                    speaking = True
                    last_voice_time = now
                    interrupt_samples += chunk_np.size

                    if utterance_samples > max_utterance_samples:
                        while utterance_samples > max_utterance_samples and aggregator:
                            removed = aggregator.pop(0)
                            utterance_samples -= removed.size

                    if interrupt_samples >= interrupt_min_samples:
                        duration_sec = interrupt_samples / float(self.sample_rate)
                        LOGGER.info(
                            "✋ Interrupting playback after %.2fs of detected speech",
                            duration_sec,
                        )
                        events_bus.emit(
                            "server", "barge_in.fire",
                            speech_s=duration_sec,
                            interrupt_min_s=self.interrupt_min_duration,
                        )
                        self._finish_tts_playback(reason="interrupt")
                        interrupt_samples = 0
                    continue
                if now - last_voice_time > finalization_timeout:
                    aggregator.clear()
                    utterance_samples = 0
                    speaking = False
                    interrupt_samples = 0
                else:
                    interrupt_samples = max(0, interrupt_samples - chunk_np.size // 2)
                continue

            # Idle (not speaking yet) / aggregating user utterance.
            # Two EOU strategies sit on top of the energy aggregation:
            # the energy-based finalisation (default) measures
            # ``finalization_timeout = silence_timeout + post_speech_grace``
            # of below-threshold audio, while the Silero path consults
            # the loaded VAD model on every chunk and finalises after
            # ``eou_hangover_s`` of consecutive non-speech predictions.
            # The Silero path tightens the tail by ~400-600 ms.
            #
            # Gate: only probe Silero while there's an utterance in
            # progress. Long silences (no speaking, empty aggregator)
            # have no EOU decision to make, and the per-chunk torch
            # call is ~1-3 ms — running it 10 Hz during idle is wasted
            # CPU on the listen loop.
            silero_says_speech: Optional[bool] = None
            if use_silero_eou and (speaking or aggregator):
                silero_says_speech = self._silero_eou_predict(vad_np)

            if energy_raw > dynamic_threshold:
                aggregator.append(chunk_np)
                utterance_samples += chunk_np.size
                speaking = True
                last_voice_time = now
                if silero_says_speech is True:
                    last_speech_time = now
                    eou_active = True

                if utterance_samples > max_utterance_samples:
                    while utterance_samples > max_utterance_samples and aggregator:
                        removed = aggregator.pop(0)
                        utterance_samples -= removed.size
            elif speaking:
                aggregator.append(chunk_np)
                utterance_samples += chunk_np.size
                # Silero gets to lead the finalisation decision when
                # enabled; the energy timeout is the safety net.
                # ``silero_says_speech is None`` means the model wasn't
                # available this frame — defer to the energy fallback
                # rather than firing on a single missed probe.
                if silero_says_speech is True:
                    last_speech_time = now
                    eou_active = True
                silero_finalize = (
                    use_silero_eou
                    and eou_active
                    and silero_says_speech is False
                    and (now - last_speech_time) > eou_hangover_s
                )
                energy_finalize = (now - last_voice_time) > finalization_timeout
                if silero_finalize or energy_finalize:
                    utterance = (
                        np.concatenate(aggregator) if aggregator else np.array([], dtype=np.float32)
                    )
                    aggregator.clear()
                    utterance_samples = 0
                    interrupt_samples = 0
                    speaking = False
                    eou_active = False
                    last_speech_time = 0.0

                    if utterance.size >= min_utterance_samples:
                        if self._handle_utterance(utterance):
                            break
            else:
                if aggregator:
                    aggregator.clear()
                    utterance_samples = 0

    def _run_blocking_loop(self) -> None:
        while True:
            total_start = time.time()
            audio = self._record_blocking_chunk()
            if audio is None:
                continue
            text = self._transcribe_audio(audio)
            if not text:
                continue
            should_stop = self._process_text(text)
            LOGGER.info("⚡ Total response time: %.3fs", time.time() - total_start)
            if should_stop:
                break

    def _record_blocking_chunk(self) -> Optional[np.ndarray]:
        if self.rust_available and self.audio_buffer is not None:
            try:
                start = time.time()
                audio_chunk = self.audio_buffer.record_chunk()
                processed = self.audio_buffer.preprocess_for_vad(audio_chunk)
                LOGGER.debug("🦀 Rust audio recording: %.3fs", time.time() - start)
                return np.asarray(processed, dtype=np.float32)
            except Exception as exc:
                LOGGER.error("❌ Rust audio recording failed: %s", exc)
                return None

        try:
            import sounddevice as sd  # type: ignore

            audio = sd.rec(
                self.chunk_size, samplerate=self.sample_rate, channels=1, dtype="float32"
            )
            sd.wait()
            return np.asarray(audio).squeeze()
        except Exception as exc:
            LOGGER.error("❌ Python audio recording failed: %s", exc)
            return None


__all__ = ["ListenLoopMixin"]
