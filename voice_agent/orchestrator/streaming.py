"""Sentence-level streaming pipeline (LLM → SentenceBuffer → TTS).

Tool-dispatch acknowledgement: when the LLM emits a tool call without
first speaking any preamble (which is what our conversational persona
makes Qwen3 do reliably — testing showed instructing the LLM to "say a
sentence then call the tool" makes it speak the sentence and stop),
the streaming pipeline injects a canned acknowledgement sentence into
the TTS stream so the user doesn't sit in silence during the ~1-2s
network roundtrip. Sampled randomly from ``_TOOL_DISPATCH_ACKS`` for
variety. Skipped when the LLM did stream content this round (don't
double-acknowledge).

This is the §3 / §16.9 first-audio target path. The producer/consumer
split is what keeps barge-in alive while audio is in flight:

  Producer (asyncio loop thread) — drives ``llm.stream`` → SentenceBuffer
  → ``tts.synth_stream`` → ``chunk_queue.put``.

  Consumer (worker thread or, for unsendable Rust buffers, the listen
  loop) — drains ``chunk_queue`` and calls ``audio_buffer.play_audio``.

The class-level constants below name the timeouts; see
``AGENT_INTERNALS.md`` §3 / §4 for the load-bearing reasons.

Latency note: the streaming path's first-audio cost is the LLM TFFT
plus XTTS' first-chunk render plus the browser ``FRESH_HEAD_MS``
buffer; this file's overhead is just queue hops (sub-ms). The
``_STREAM_LOCK`` serialisation is also off the listen-loop thread
so it doesn't block barge-in.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import random
import time
from typing import Any, List, Optional

from voice_agent import events as events_bus
from voice_agent.contracts.types import AudioChunk, Message
from voice_agent.observability import span
from voice_agent.streaming import MarkdownStripper, SentenceBuffer

LOGGER = logging.getLogger(__name__)

# Canned acknowledgements spoken to TTS when the LLM emits a tool call
# without preamble. Sampled randomly so back-to-back searches don't
# produce identical "Let me check that" robot speech.
_TOOL_DISPATCH_ACKS = (
    "Let me check that.",
    "Hold on, looking it up.",
    "One second, checking.",
    "Let me look that up.",
    "Hang on a sec.",
)


class StreamingMixin:
    """Drives the LLM-stream → SentenceBuffer → TTS-stream pipeline."""

    # Streaming lifecycle timeouts. Named so a future operator can find
    # them without grepping anonymous floats.
    _STREAM_CONSUMER_POLL_S = 0.05         # how often to wake the chunk-queue consumer
    _STREAM_PRODUCER_SETTLE_S = 2.0        # max wait for producer.future.result() in finally
    _STREAM_PLAYBACK_DRAIN_DEADLINE_S = 120.0  # ceiling for waiting on browser playout
    _STREAM_PLAYBACK_POLL_S = 0.05         # how often to recheck is_playback_active
    _SHUTDOWN_WORKER_JOIN_S = 2.0          # ceiling on join() during agent shutdown

    _STREAM_SENTINEL: Any = object()

    def _streaming_supported(self) -> bool:
        """True iff both LLM and TTS providers advertise streaming support.

        ``tts.streaming`` is the contract flag; ``llm.stream`` may exist as
        a method even on non-streaming backends, so we check it's *callable*
        rather than just present (Protocols satisfy ``hasattr`` for typed
        attributes too).
        """

        return bool(getattr(self.tts, "streaming", False)) and callable(
            getattr(self.llm, "stream", None)
        )

    def _stream_response(self, user_text: str) -> Optional[str]:
        """Drive the LLM-stream → SentenceBuffer → TTS-stream pipeline.

        Architecture: the asyncio loop thread owns the LLM SSE / TTS
        synthesis pipeline; audio chunks land on a thread-safe
        ``queue.Queue``. **Which thread runs this consumer matters for
        barge-in:**

        * For thread-safe audio buffers (e.g. browser transport's
          ``_BrowserAudioBuffer``), :meth:`_process_text` calls this on a
          background worker so the listen loop keeps polling
          ``record_chunk`` and can fire ``_finish_tts_playback("interrupt")``
          while audio is still streaming. **Required** to honour the
          project's "user must be able to interrupt the agent" rule.
        * For the local Rust ``AudioBuffer`` (``#[pyclass(unsendable)]``),
          ``play_audio`` must run on the buffer's owner thread; the agent
          falls back to running this consumer inline on the listen loop,
          which blocks barge-in detection for the full response duration.
          That's a known regression for the local-Rust path; fixing it
          requires moving buffer ownership to a dedicated playback thread.

        The consumer guards against playing chunks queued *before* the
        listen loop fired barge-in by checking ``_tts_playing`` — once
        the listen loop sets it to ``False``, in-flight chunks are
        dropped instead of replayed onto the (already-cleared) buffer.
        """

        loop = self._loop
        assert loop is not None, "agent loop not initialized"

        # Block any concurrent streaming worker. Without this, two
        # back-to-back utterances can spawn two workers that both call
        # XTTS' (non-reentrant) ``inference_stream`` on the same model,
        # corrupting the GPT KV cache or raising from torch. The wait
        # happens on this worker thread, NOT the listen loop, so
        # barge-in detection keeps polling while we wait.
        with self._stream_lock:
            chunk_queue: "queue.Queue[Any]" = queue.Queue(maxsize=64)
            result: dict = {"text": None, "first_chunk": False}

            async def producer() -> None:
                try:
                    text, first_chunk = await self._stream_response_async(
                        user_text, chunk_queue=chunk_queue
                    )
                    result["text"] = text
                    result["first_chunk"] = first_chunk
                finally:
                    # Always wake the consumer so it can stop draining.
                    chunk_queue.put(self._STREAM_SENTINEL)

            future = asyncio.run_coroutine_threadsafe(producer(), loop)
            self._stream_future = future
            self._start_tts_playback()
            had_audio = False

            try:
                while True:
                    try:
                        item = chunk_queue.get(timeout=self._STREAM_CONSUMER_POLL_S)
                    except queue.Empty:
                        if future.done():
                            break
                        continue
                    if item is self._STREAM_SENTINEL:
                        break
                    # If barge-in already fired (listen loop cleared the
                    # buffer and set `_tts_playing=False`), drop in-flight
                    # chunks rather than re-filling the buffer.
                    if not self._tts_playing:
                        continue
                    self._play_streamed_chunk(item)
                    had_audio = True
            finally:
                # Drain any remaining chunks the producer pushed before sentinel.
                while True:
                    try:
                        item = chunk_queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is self._STREAM_SENTINEL:
                        continue
                    if not self._tts_playing:
                        continue
                    self._play_streamed_chunk(item)
                    had_audio = True

                # Wait briefly for the producer to settle so any exception is
                # surfaced (and so its assistant-turn persistence can finish).
                try:
                    future.result(timeout=self._STREAM_PRODUCER_SETTLE_S)
                except asyncio.CancelledError:
                    LOGGER.info("✋ streaming response cancelled (barge-in)")
                except Exception as exc:
                    LOGGER.error("❌ streaming response failed: %s", exc)

                # Producer finishes producing audio much faster than the
                # browser plays it (XTTS RTF ~0.1 on GPU; browser plays at
                # 1× real time). If we call _finish_tts_playback now, its
                # ``audio_buffer.stop_playback()`` would tell the browser
                # to drop everything it has queued — cutting the user off
                # mid-response. Wait for the wall-clock estimate of
                # "browser has played out the queued audio" to elapse,
                # short-circuiting if the listen loop fires barge-in
                # (which sets _tts_playing=False and tears down on its own).
                if had_audio and self.audio_buffer is not None:
                    deadline = time.time() + self._STREAM_PLAYBACK_DRAIN_DEADLINE_S
                    while time.time() < deadline and self._tts_playing:
                        try:
                            if not self.audio_buffer.is_playback_active():
                                break
                        except Exception:  # pragma: no cover
                            break
                        time.sleep(self._STREAM_PLAYBACK_POLL_S)

                reason = "completed" if had_audio else "interrupt"
                self._finish_tts_playback(reason=reason)
                # Only clear if we still own the slot — a fresh streaming
                # response launched by the listen loop after barge-in may
                # have already replaced it.
                if self._stream_future is future:
                    self._stream_future = None

            return result["text"]

    async def _stream_response_async(
        self,
        user_text: str,
        *,
        chunk_queue: "queue.Queue[Any]",
    ) -> tuple[Optional[str], bool]:
        """Async core: produce TTS audio chunks into ``chunk_queue``.

        When ``self._tools_enabled`` is True the LLM may emit tool-call
        tokens mid-stream. Those don't reach the speaker; the inner
        sentence-iter dispatches them via the ``ToolRegistry``, appends
        the assistant turn so far + tool result messages, and restarts
        the LLM stream with the augmented context. Bounded by
        ``_MAX_TOOL_DISPATCH_ROUNDS`` so a misbehaving model can't loop.
        """

        # Latency decomposition events — emit-only, no behavior change.
        # Tracking the gap between STT done and "first WS audio sent" was
        # opaque from the JSONL alone; these four markers decompose the
        # server-side cost into prompt-build / LLM-TTFT / sentence-wait /
        # TTS-first-chunk so a regression can be localised. ``emit()`` is
        # sub-microsecond non-blocking (JSONL sink runs on a background
        # queue) so this is zero-cost on the hot path.
        events_bus.emit("server", "pipeline.stream_start", user_text_len=len(user_text or ""))
        # FSM: DRAFTING is fired synchronously by ``_handle_utterance``
        # in the listen loop BEFORE we get here (see comment there).
        # Firing it from this async producer would arrive on the bus
        # AFTER ``_start_tts_playback`` already fired SPEAKING, which
        # would corrupt the timing tracker's per-phase math.
        base_messages = await self._build_llm_messages_async(focus_text=user_text)
        events_bus.emit(
            "server", "pipeline.prompt_built",
            n_messages=len(base_messages),
            chars=sum(len((m.content or "")) for m in base_messages),
        )
        sentence_buf = SentenceBuffer()
        # Strips markdown markers (`*`, ``**``, `` ` ``, bullet/header
        # line prefixes) before they reach the sentence buffer / TTS /
        # saved transcript. Persona rule "speak only words" — when the
        # LLM emits markdown anyway it eats the 150-token voice cap on
        # formatting and the reply ends mid-word. See
        # AGENT_INTERNALS.md "LLM cuts mid-sentence" entry.
        stripper = MarkdownStripper()
        spoken_parts: List[str] = []
        thinking_parts: List[str] = []
        first_token_emitted = False
        first_sentence_emitted = False

        async def sentence_iter():
            nonlocal base_messages, first_token_emitted, first_sentence_emitted
            tools_arg = (
                self.tools.schemas() if self._tools_enabled and self.tools else None
            )

            for round_idx in range(self._MAX_TOOL_DISPATCH_ROUNDS):
                round_text_parts: List[str] = []
                round_tool_calls: List[Any] = []
                events_bus.emit("server", "llm.stream_start", round=round_idx)
                try:
                    async for token in self.llm.stream(base_messages, tools=tools_arg):
                        if token.is_thinking:
                            thinking_parts.append(token.text)
                            continue
                        if token.is_tool_call:
                            round_tool_calls.extend(token.tool_calls)
                            continue
                        # Plain content token
                        if not first_token_emitted:
                            events_bus.emit("server", "llm.first_token", round=round_idx)
                            first_token_emitted = True
                        clean = stripper.feed(token.text)
                        if not clean:
                            continue
                        round_text_parts.append(clean)
                        spoken_parts.append(clean)
                        sentence_buf.feed(clean)
                        for sentence in sentence_buf.drain_complete():
                            if not first_sentence_emitted:
                                events_bus.emit(
                                    "server", "llm.first_sentence",
                                    chars=len(sentence),
                                )
                                first_sentence_emitted = True
                            yield sentence
                except asyncio.CancelledError:
                    # Barge-in: skip everything else, including tool dispatch.
                    raise
                except Exception:
                    LOGGER.warning(
                        "LLM stream errored mid-response; flushing partial",
                        exc_info=True,
                    )
                    break

                if not round_tool_calls:
                    # Clean exit — no tool call requested this round.
                    break

                # Flush whatever's still buffered BEFORE the tool fires.
                # Without this, a partial sentence like "let me check
                # that for you" sits in ``sentence_buf`` until the next
                # round's tokens push it past a punctuation boundary —
                # which means the user hears nothing during the search,
                # defeating the latency mitigation that depends on the
                # LLM speaking before the tool call.
                tail = stripper.flush()
                if tail:
                    round_text_parts.append(tail)
                    spoken_parts.append(tail)
                    sentence_buf.feed(tail)
                for sentence in sentence_buf.drain_all():
                    yield sentence

                # If the LLM emitted no spoken content this round (the
                # common case with Qwen3 + conversational persona — the
                # model goes straight to tool_call), inject a canned
                # acknowledgement so the user hears something during
                # the tool's network roundtrip instead of sitting in
                # ~1-2s of dead air. ``round_text_parts`` is the only
                # source of content emitted this round, so an empty
                # join is the precise "model went straight to tool"
                # signal.
                #
                # Only inject on the FIRST round. Subsequent rounds
                # (round_idx > 0) are continuations of the same tool
                # dispatch — a canned ack on every empty round would
                # produce "Let me check that. ... Hold on, looking it
                # up. ... One second, checking." back-to-back across a
                # multi-round chain. One ack per turn is enough.
                if round_idx == 0 and not "".join(round_text_parts).strip():
                    yield random.choice(_TOOL_DISPATCH_ACKS)

                # The model wants to call tools. Persist the assistant
                # turn so far (which may contain user-facing text *and*
                # the tool call) plus a tool-role message per dispatch,
                # then re-stream with the augmented context.
                # ``round_text_parts`` holds STRIPPED content (post-
                # MarkdownStripper) — that's what gets fed back as the
                # assistant's prior turn. Intentional: surfacing
                # markdown to the model as its own "history" reinforces
                # the bad pattern; cleaned text is what the user
                # actually heard.
                round_text = "".join(round_text_parts)
                base_messages = await self._dispatch_tools_into_messages(
                    base_messages,
                    round_text,
                    round_tool_calls,
                    log_label="stream-dispatch tool",
                )
            else:
                # for/else: ran out of rounds without breaking (i.e. every
                # iteration produced tool calls). Emit a warning so the
                # operator notices a misbehaving model.
                LOGGER.warning(
                    "streaming tool dispatch capped after %d rounds",
                    self._MAX_TOOL_DISPATCH_ROUNDS,
                )

            # Flush the sentence buffer's tail so the speaker hears any
            # final fragment without punctuation. Skipped on cancellation.
            tail = stripper.flush()
            if tail:
                spoken_parts.append(tail)
                sentence_buf.feed(tail)
            for sentence in sentence_buf.drain_all():
                yield sentence
            if stripper.markdown_seen:
                # Persona drift signal: the LLM emitted markdown despite
                # the "speak only words" rule. Logged once per turn so
                # an operator can correlate prompt regressions with the
                # 150-token cap firing.
                LOGGER.warning(
                    "🛟 stripped markdown from voice reply — persona prompt "
                    "is leaking; check config/persona_core.md"
                )
                events_bus.emit("server", "llm.markdown_stripped")

        first_chunk = False
        turn_start = time.time()
        async for audio_chunk in self.tts.synth_stream(sentence_iter()):
            if not first_chunk:
                elapsed = time.time() - turn_start
                LOGGER.info("🟢 first audio chunk after %.3fs", elapsed)
                events_bus.emit(
                    "server", "tts.first_chunk",
                    elapsed_s=round(elapsed, 3),
                )
                first_chunk = True
            await self._enqueue_audio(chunk_queue, audio_chunk)

        response = "".join(spoken_parts).strip()
        if response:
            thinking_text = (
                "".join(thinking_parts).strip() if thinking_parts else None
            )
            self._persist_assistant_response(
                response, user_text=user_text, thinking=thinking_text or None,
            )

            # Dedup tracking + assistant-line log. The non-streaming
            # path runs these in `_process_text` after `_query_llm`
            # returns; for streaming, `_process_text` may not block on
            # the result (it dispatches to a worker thread when the
            # buffer is thread-safe), so we record state here instead.
            normalized = response.strip().lower()
            now = time.time()
            if (
                normalized
                and self._last_response_text == normalized
                and now - self._last_response_timestamp < self.duplicate_window
            ):
                # The audio is already (partially) on the wire; we can't
                # un-speak it. Log so the operator notices that the
                # model is repeating itself.
                LOGGER.info(
                    "🔁 streaming repeated a recent response (%.2fs window)",
                    now - self._last_response_timestamp,
                )
            self._last_response_text = normalized
            self._last_response_timestamp = now
            LOGGER.info("🤖 AI: %s", response)
        return response, first_chunk

    async def _enqueue_audio(
        self,
        chunk_queue: "queue.Queue[Any]",
        chunk: AudioChunk,
    ) -> None:
        """Hand a chunk to the main-thread consumer with backpressure.

        ``put_nowait`` is the fast path. If the queue is full (consumer is
        slow, e.g. on a long sentence), we yield to the event loop and
        retry. The main thread blocks on ``play_audio`` for one chunk's
        duration, so the worst case is ~one chunk-duration of stall.
        """

        try:
            chunk_queue.put_nowait(chunk)
            return
        except queue.Full:
            pass

        loop = asyncio.get_running_loop()
        # ``queue.Queue.put`` is blocking; offload to the executor so we
        # don't peg the asyncio thread waiting for the consumer.
        await loop.run_in_executor(None, chunk_queue.put, chunk)

    def _play_streamed_chunk(self, chunk: AudioChunk) -> None:
        """Push a TTS audio chunk to the speaker. Called from the main thread."""

        if chunk.samples.size == 0:
            return
        if self.audio_buffer is not None:
            try:
                self.audio_buffer.play_audio(chunk.samples, int(chunk.sample_rate))
            except Exception as exc:  # pragma: no cover - rust path edge
                LOGGER.debug("rust play_audio failed: %s", exc)
                self._play_streamed_chunk_python(chunk)
            return
        self._play_streamed_chunk_python(chunk)

    def _play_streamed_chunk_python(self, chunk: AudioChunk) -> None:
        try:
            import sounddevice as sd  # type: ignore

            sd.play(chunk.samples, int(chunk.sample_rate), blocking=True)
        except Exception as exc:  # pragma: no cover
            LOGGER.debug("sounddevice playback failed: %s", exc)

    def _cancel_streaming_if_active(self) -> None:
        """Cancel any in-flight streaming response (called on barge-in)."""

        future = self._stream_future
        if future is None or future.done():
            return
        future.cancel()


__all__ = ["StreamingMixin"]
