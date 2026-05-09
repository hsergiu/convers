"""Per-turn prompt assembly + LLM dispatch + perceptual side-channels.

Owns the path that, given a user utterance, produces the message
list handed to the LLM:

* ``_build_llm_messages_async`` — semantic recall (RAG dedup against
  rolling memory), graph context, emotion hint, vision hint.
* ``_query_llm`` / ``_complete_with_tools`` — non-streaming LLM call
  with tool-dispatch loop bounded by ``_MAX_TOOL_DISPATCH_ROUNDS``.
* ``_dispatch_tools_into_messages`` / ``_serialize_tool_result`` —
  shared by streaming + batched paths so the wire format stays
  consistent.
* ``_transcribe_audio`` — bridge from listen-loop thread to the
  asyncio STT.
* ``_persist_*`` — fire-and-forget memory + recorder writes.
* The "fire emotion / vision keyframe / capture audio frame" hooks
  invoked from the listen loop on EOU.

Latency note: this is the sequential STT → LLM → TTS critical path's
LLM half. The non-streaming ``_query_llm`` is only used when streaming
isn't supported (no XTTS, no LLM streaming); the streaming path
calls ``_build_llm_messages_async`` directly. The hot LLM call itself
runs on the asyncio loop thread; this module's overhead is dict
manipulation only (sub-ms).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from voice_agent import events as events_bus
from voice_agent.contracts.types import AudioFrame, ConversationEvent, Message
from voice_agent.observability import span

LOGGER = logging.getLogger(__name__)


def _capture_camera_frame(device_index: int = 0):
    """One-shot camera capture for VLM keyframes.

    Lazy-imports OpenCV; returns ``None`` (silently) if the device is
    unavailable. The camera handle is opened, two frames are read (the
    first is discarded as a UVC warm-up), then the handle is released —
    we explicitly do *not* hold the camera open between turns. That keeps
    the privacy posture simple ("camera is on only while the indicator
    file exists") and avoids fighting the user's other camera consumers.

    Returned ``VideoFrame.pixels`` is **RGB** (uint8, HWC). Callers can
    forward it to PIL / mediapipe / VLMs without channel-swap surprises.
    """

    try:
        import cv2  # type: ignore
    except ImportError:
        LOGGER.debug("vision keyframe skipped: opencv not installed")
        return None
    try:
        from voice_agent.contracts.types import VideoFrame
    except ImportError:  # pragma: no cover
        return None

    cap = cv2.VideoCapture(device_index)
    try:
        if not cap.isOpened():
            LOGGER.debug("vision keyframe skipped: camera not available")
            return None
        # Discard the first frame — many UVC webcams over-/under-expose
        # the very first capture after a cold open.
        cap.read()
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        # Normalise to RGB at the boundary: callers downstream
        # (``Image.fromarray``, the VLM HTTP path) all assume RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return VideoFrame(pixels=rgb, width=w, height=h, timestamp=time.time())
    finally:
        cap.release()


def _maybe_dump_stt_input(
    audio: np.ndarray, text: Optional[str], sample_rate: int
) -> None:
    """When ``VOICE_AGENT_STT_DUMP_DIR`` is set, save (wav, txt) for the
    exact audio handed to STT. Debugging tool — off by default; the
    privacy-floor recorder is a separate provider with rotation."""

    dump_dir = os.getenv("VOICE_AGENT_STT_DUMP_DIR", "").strip()
    if not dump_dir:
        return
    try:
        import wave

        target = Path(dump_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)

        # Sequential numbering survives process restarts via a tiny counter
        # file. Race-tolerant enough for single-process usage.
        counter_path = target / ".counter"
        try:
            counter = int(counter_path.read_text().strip()) + 1
        except (FileNotFoundError, ValueError):
            counter = 1
        counter_path.write_text(str(counter))

        wav_path = target / f"utt_{counter:04d}.wav"
        txt_path = target / f"utt_{counter:04d}.txt"

        samples = np.clip(np.asarray(audio, dtype=np.float32) * 32767.0, -32768, 32767)
        pcm16 = samples.astype("<i2").tobytes()
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes(pcm16)
        txt_path.write_text((text or "").strip() + "\n", encoding="utf-8")
        LOGGER.debug("📼 STT dump → %s (%d samples)", wav_path.name, len(audio))
    except Exception as exc:  # pragma: no cover - debug helper, never crash agent
        LOGGER.warning("STT dump failed: %s", exc)


class PromptMixin:
    """Per-turn prompt building, LLM dispatch, and side-channel hooks."""

    _MAX_TOOL_DISPATCH_ROUNDS = 4

    _EMOTION_HINT_MIN_INTENSITY = 0.2

    # --- LLM ---------------------------------------------------------------

    def _query_llm(self, user_text: str) -> Optional[str]:
        loop = self._loop
        assert loop is not None, "agent loop not initialized"

        messages = self._build_llm_messages(focus_text=user_text)
        future = asyncio.run_coroutine_threadsafe(
            self._complete_with_tools(messages), loop
        )
        try:
            with span("llm.complete"):
                completion_text = future.result()
        except Exception as exc:
            LOGGER.error("❌ LLM completion failed: %s", exc)
            return None
        return completion_text or None

    async def _complete_with_tools(self, messages: List[Message]) -> Optional[str]:
        """LLM call + tool-dispatch loop (batched path).

        Per §3.4 / §16.9 Phase 7: pass schemas to the model; if the model
        responds with ``tool_calls``, dispatch each, append a tool-role
        message, and re-invoke ``complete``. Bounded by
        ``_MAX_TOOL_DISPATCH_ROUNDS`` so a misbehaving model can't loop
        forever.
        """

        from voice_agent.services.tools.registry import ToolRegistry  # local for test mockability

        tools_arg = self.tools.schemas() if self._tools_enabled and self.tools else None
        working: List[Message] = list(messages)

        for _ in range(self._MAX_TOOL_DISPATCH_ROUNDS):
            completion = await self.llm.complete(working, tools=tools_arg)
            if not completion.tool_calls:
                return completion.text or None

            # Append the assistant turn that requested the tools, then
            # dispatch each call and append the tool-role results, so
            # the next round's ``messages`` matches OpenAI's expected
            # schema. Tool messages carry results back to the model;
            # role is "tool" per OpenAI convention. ``name`` and
            # ``tool_call_id`` are encoded in the content for backends
            # that don't model the role/name distinction natively
            # (Ollama / non-OpenAI compats vary here).
            working = await self._dispatch_tools_into_messages(
                working,
                completion.text or "",
                completion.tool_calls,
                log_label="dispatching tool",
            )

        # Hit the dispatch cap — return whatever text the last completion
        # produced rather than nothing, plus log so the user sees the cap.
        LOGGER.warning(
            "tool dispatch capped after %d rounds; returning last partial",
            self._MAX_TOOL_DISPATCH_ROUNDS,
        )
        return completion.text or None

    @staticmethod
    def _serialize_tool_result(name: str, call_id: str, result: Any) -> str:
        try:
            payload = json.dumps(result, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            payload = json.dumps({"error": "non-serializable tool result"})
        if call_id:
            return f"[tool:{name} id={call_id}] {payload}"
        return f"[tool:{name}] {payload}"

    async def _dispatch_tools_into_messages(
        self,
        messages: List[Message],
        assistant_text: str,
        calls: List[Any],
        *,
        log_label: str = "dispatching tool",
    ) -> List[Message]:
        """Append the assistant turn that requested tools, then dispatch
        each call and append a ``role="tool"`` message per result.

        Both the batched (`_complete_with_tools`) and streaming
        (``_stream_response_async``'s inner ``sentence_iter``) paths
        do the same sequence: assistant turn that triggered the calls,
        then one tool-result message per call. Centralising the loop
        here keeps the wire format consistent across both paths and
        means a tool-related fix only needs one edit.
        """

        augmented = list(messages)
        augmented.append(Message(role="assistant", content=assistant_text or ""))
        for call in calls:
            LOGGER.info(
                "🛠️ %s %s(%s)",
                log_label, call.name, list(call.arguments.keys()),
            )
            with span(f"tool.{call.name}"):
                result = await self.tools.dispatch(call.name, call.arguments)
            tool_content = self._serialize_tool_result(call.name, call.id, result)
            augmented.append(Message(role="tool", content=tool_content))
            # Persist the tool result so end-of-session reflections see
            # what the agent searched for. NOT embedded (role="tool" is
            # outside ``_RECALLABLE_ROLES`` in SQLiteRAG) — the
            # individual result snippets that the LLM saw are embedded
            # separately by the tool itself via ``embed_and_store_raw``.
            # We DO NOT persist ``assistant_text`` here: the streaming
            # path's final ``_persist_assistant_response`` covers the
            # full spoken response (including the pre-tool fragment),
            # so persisting it again would duplicate.
            self._persist_turn("tool", tool_content)
        return augmented

    # --- STT ---------------------------------------------------------------

    def _transcribe_audio(self, audio: np.ndarray) -> Optional[str]:
        loop = self._loop
        assert loop is not None, "agent loop not initialized"

        events_bus.emit(
            "server", "stt.start",
            samples=int(audio.size), sample_rate=self.sample_rate,
        )
        future = asyncio.run_coroutine_threadsafe(self.stt.transcribe(audio), loop)
        try:
            with span("stt.transcribe"):
                transcript = future.result()
        except Exception as exc:
            LOGGER.error("❌ Transcription failed: %s", exc)
            events_bus.emit("server", "stt.error", error=str(exc))
            return None
        text = transcript.text or None
        events_bus.emit("server", "stt.done", text=text, char_count=len(text or ""))
        _maybe_dump_stt_input(audio, text, self.sample_rate)
        return text

    # --- Persistence helpers ------------------------------------------------

    def _persist_turn(self, role: str, text: str) -> None:
        if not text:
            return
        evt = ConversationEvent(
            kind=role,
            payload={"role": role, "text": text},
            timestamp=datetime.now(timezone.utc),
        )
        if self.memory_store is not None:
            self._fire_and_forget(self.memory_store.append(evt))
        if self.recorder is not None:
            self._fire_and_forget(self.recorder.write_event(evt))

    def _persist_assistant_response(
        self,
        response: str,
        *,
        user_text: str,
        thinking: Optional[str] = None,
    ) -> None:
        """Append + persist + extract for an assistant turn.

        Both the streaming response (``_stream_response_async``) and the
        non-streaming response (``_process_text``) call this. Combines:

        * working-memory append (``self.memory.add_assistant``)
        * persisted ``ConversationEvent`` write to the memory store and
          recorder (fire-and-forget — async I/O must not gate the turn)
        * graph extraction (``_trigger_graph_extraction``)

        ``thinking`` is the optional ``<think>``-block text the streaming
        path collects from reasoning models; non-streaming responses pass
        ``None`` and the payload omits the key. ``user_text`` feeds the
        graph extractor's "what triggered this turn" context.
        """

        if not response:
            return
        self.memory.add_assistant(response)
        payload: Dict[str, Any] = {"role": "assistant", "text": response}
        if thinking:
            payload["thinking"] = thinking
        evt = ConversationEvent(
            kind="assistant",
            payload=payload,
            timestamp=datetime.now(timezone.utc),
        )
        if self.memory_store is not None:
            self._fire_and_forget(self.memory_store.append(evt))
        if self.recorder is not None:
            self._fire_and_forget(self.recorder.write_event(evt))
        self._trigger_graph_extraction(user_text, response)

    def _build_tool_registry(self) -> None:
        """Construct ``ToolRegistry`` and populate with built-in tools.

        Per §3.4 / §16.9 Phase 7, tools are gated by the LLM provider's
        ``supports_tools`` flag — we don't even build the registry when
        the LLM can't call back. ``web_search`` is added when at least
        one search backend is configured (BRAVE_API_KEY or SEARXNG_URL);
        ``graph_query`` is added when a non-null graph store is loaded.
        """

        from voice_agent.services.tools.registry import ToolRegistry
        from voice_agent.services.tools.graph_query import GraphQueryTool
        from voice_agent.services.tools.web_search import WebSearchTool

        if not getattr(self.llm, "supports_tools", False):
            self.tools = None
            self._tools_enabled = False
            return

        registry = ToolRegistry()

        # ``--private`` (and ``extras.private``) propagates through the
        # config layer. When set, web_search results are NOT persisted
        # into the long-term embedder — search becomes session-local.
        extras = getattr(self.model_config, "extras", {}) or {}
        private = bool(extras.get("private", False))

        web = WebSearchTool.from_env(
            memory_store=self.memory_store,
            private=private,
        )
        if web.has_providers():
            registry.register(web)

        if self.graph is not None and getattr(self.graph, "name", "") != "null":
            registry.register(GraphQueryTool(graph=self.graph))

        if registry.names():
            self.tools = registry
            self._tools_enabled = True
            LOGGER.info("🛠️ tools enabled: %s", ", ".join(registry.names()))
        else:
            self.tools = None
            self._tools_enabled = False

    async def _build_llm_messages_async(
        self,
        *,
        focus_text: Optional[str] = None,
    ) -> List[Message]:
        """Snapshot working memory + optionally prepend graph + emotion context.

        Async-native variant. Used directly from the asyncio loop thread
        (``_stream_response_async``); the sync variant below wraps this
        with a ``run_coroutine_threadsafe`` bridge for the batched path.
        Keeping a single source of truth avoids the §3.6 / §3.7 prompt
        format drifting between the streaming and batched code paths.
        """

        messages = [Message(role=m.role, content=m.content) for m in self.memory.messages]

        prefixes: List[str] = []

        # Semantic recall — top-k past turns most similar to what the
        # user just said. The 3-layer memory design (profile + RAG +
        # rolling) lets us keep ``max_chars`` small without losing
        # long-term recall. See AGENT_INTERNALS.md.
        #
        # Dedup against the rolling-memory snapshot by content: any
        # hit that's also already in the rolling window is dropped to
        # save tokens. Content-equality is robust across session
        # boundaries (count-based "skip recent" was not — see review).
        #
        # Latency: regular RAG and the web_search recall are independent
        # I/O calls — gather them so the SQLite fetch + cosine matmul
        # of the second can overlap the first's embedder roundtrip.
        # Saves ~10-30 ms TTFT on a populated DB. Each branch keeps its
        # own try/except so a failure in one doesn't poison the other.
        if focus_text and self.memory_store is not None:
            async def _general_recall() -> List[Message]:
                try:
                    return await self.memory_store.search(
                        focus_text, k=self._recall_k
                    )
                except Exception as exc:
                    LOGGER.debug("memory recall skipped: %s", exc)
                    return []

            recalled, web_facts = await asyncio.gather(
                _general_recall(),
                self._recall_web_search_facts(focus_text),
            )
            if recalled:
                rolling_keys = {
                    (m.role, (m.content or "").strip()) for m in messages
                }
                # Split user-turn recall from assistant-turn recall and
                # present each in a frame that discourages verbatim copy.
                # The previous "- (assistant) Hello again! …" format read
                # like an exemplar of what to say, and on Llama-3-8B that
                # produced an "echo amplification" loop: the model's own
                # past greeting got re-recalled and re-emitted nearly
                # verbatim, turn after turn. Reframing assistant recall
                # as "positions you formed before" — without role tags or
                # quotation framing — pushes the model toward synthesizing
                # a new sentence that draws on the prior context rather
                # than reproducing it.
                user_facts: List[str] = []
                prior_takes: List[str] = []
                for msg in recalled:
                    snippet = (msg.content or "").strip()
                    if not snippet:
                        continue
                    if (msg.role, snippet) in rolling_keys:
                        continue  # already in rolling memory; injecting wastes tokens
                    if len(snippet) > 280:
                        snippet = snippet[:280].rsplit(" ", 1)[0] + "…"
                    if msg.role == "user":
                        user_facts.append(snippet)
                    elif msg.role == "assistant":
                        prior_takes.append(snippet)
                if user_facts or prior_takes:
                    lines = [
                        "# Background from prior conversations.",
                        "Use these as memory cues to inform what you say "
                        "next. Synthesize: form a NEW sentence, opinion, or "
                        "question in your current voice that draws on this "
                        "context. Treat it as raw material to think with, "
                        "not phrasing to reuse.",
                    ]
                    if user_facts:
                        lines.append("\nThings the user has said before:")
                        for s in user_facts:
                            lines.append(f"- {s}")
                    if prior_takes:
                        lines.append(
                            "\nPositions or observations you formed in "
                            "earlier turns (these are your prior thinking "
                            "— build on them, do not restate them):"
                        )
                        for s in prior_takes:
                            lines.append(f"- {s}")
                    prefixes.append("\n".join(lines))

            # Web-search recall (already gathered above). Kept behind a
            # 30-day TTL because web facts go stale faster than
            # conversational memory; older snippets are dropped at query
            # time (the SQLite store applies the cutoff in its WHERE
            # clause). Limited to a small k to keep prompt budget tight.
            if web_facts:
                prefixes.append(web_facts)

        if self._inject_graph and self.graph is not None and focus_text:
            try:
                ctx = await self._render_graph_context(focus_text)
            except Exception as exc:  # pragma: no cover
                LOGGER.debug("graph context retrieval skipped: %s", exc)
                ctx = ""
            if ctx:
                prefixes.append(ctx)

        emotion_hint = self._emotion_hint_line()
        if emotion_hint:
            prefixes.append(emotion_hint)

        vision_hint = self._vision_hint_line()
        if vision_hint:
            prefixes.append(vision_hint)

        search_hint = self._explicit_search_hint(focus_text)
        if search_hint:
            prefixes.append(search_hint)

        if prefixes:
            # Insert AFTER the persona system message (if present) so the
            # volatile per-turn block (RAG + graph + emotion/vision/search
            # hints) lands at index 1, not 0. The persona — by far the
            # largest stable block — must stay at the front for
            # llama-server's prefix cache to hit turn-over-turn. Inserting
            # the volatile block at index 0 displaces the persona by one,
            # so the longest cached common prefix becomes empty and the
            # entire persona is re-prefilled every turn (~150–400 ms TFFT
            # penalty on Qwen3-30B-A3B with --n-cpu-moe). Confirmed by a
            # 3-expert latency review against this code path.
            insert_at = 1 if (messages and messages[0].role == "system") else 0
            messages.insert(
                insert_at, Message(role="system", content="\n\n".join(prefixes))
            )
        return messages

    def _build_llm_messages(self, *, focus_text: Optional[str] = None) -> List[Message]:
        """Sync bridge used by the batched (non-streaming) path."""

        loop = self._loop
        if loop is None:
            return [Message(role=m.role, content=m.content) for m in self.memory.messages]
        future = asyncio.run_coroutine_threadsafe(
            self._build_llm_messages_async(focus_text=focus_text), loop
        )
        try:
            return future.result(timeout=2.0)
        except Exception as exc:  # pragma: no cover
            LOGGER.debug("graph context retrieval skipped: %s", exc)
            return [Message(role=m.role, content=m.content) for m in self.memory.messages]

    async def _render_graph_context(self, focus_text: str) -> str:
        sub = await self.graph.neighborhood(focus_text, depth=2, limit=20)
        return await self.graph.render_for_prompt(sub)

    def _trigger_graph_extraction(self, user_text: str, assistant_text: str) -> None:
        if self.graph_extractor is None or not self._extract_graph:
            return
        # Fire-and-forget — the extractor handles its own LLM errors and
        # the next turn proceeds without waiting on extraction. This is
        # the right §3.6 trade-off (cheap, no eval gate yet).
        self._fire_and_forget(
            self.graph_extractor.extract_and_upsert(user_text, assistant_text)
        )

    def _fire_emotion_detect(self, audio: np.ndarray) -> None:
        if self.emotion is None:
            return
        if getattr(self.emotion, "name", "") == "null":
            return
        # Hand the array off by reference; the heuristic provider is
        # microsecond-fast and the wav2vec2 path runs on the executor.
        self._fire_and_forget(
            self.emotion.detect(np.ascontiguousarray(audio, dtype=np.float32), self.sample_rate)
        )

    def _fire_vision_keyframe(self) -> None:
        """Capture one camera frame and hand it to the analyzer.

        Per §3.8 / §12.5.4 this runs on EOU and the result decorates the
        *next* turn. Privacy guarded — does nothing unless the user
        explicitly opted in. The camera open + ``cap.read()`` is pushed
        to the executor (via the asyncio loop) so it can NOT block the
        streaming-loop thread for the ~500 ms cold-open latency on many
        UVC webcams.
        """

        if not self._vision_enabled or self.vision is None:
            return
        if "keyframe" not in getattr(self.vision, "modes", []):
            return
        self._fire_and_forget(self._capture_and_analyze_async())

    async def _capture_and_analyze_async(self):
        loop = asyncio.get_running_loop()
        frame = await loop.run_in_executor(None, _capture_camera_frame)
        if frame is None:
            return
        await self.vision.analyze_keyframe(frame)

    def _vision_hint_line(self) -> str:
        """Render the most recent VLM scene summary as a system-prompt line."""

        if not self._inject_vision or self.vision is None:
            return ""
        try:
            latest = self.vision.latest()
        except Exception:  # pragma: no cover
            return ""
        if latest is None:
            return ""
        summary = (latest.payload.get("summary") or "").strip() if latest.payload else ""
        if not summary:
            return ""
        return f"Scene context (camera): {summary}"

    # Patterns the user uses to explicitly ask for a web search. Both EN
    # and RO since the agent is multilingual. Word-boundary-anchored so
    # "google" matches the verb but not "googled" mid-word incidentally.
    # Voice users skew telegraphic ("look up X") AND wordy ("use the web
    # tool to search anything"); both have to fire.
    #
    # Anti-pattern: bare ``\bsearch\b`` over-fires on "I'll search my
    # memory" / "search my drive". Every alternation here requires a
    # disambiguating word *after* "search" (the web/online/for/…) so the
    # idiom "search me, no idea" doesn't trigger.
    _EXPLICIT_SEARCH_PATTERN = re.compile(
        r"\b("
        # Direct "search …" forms.
        r"search (?:the (?:web|internet|net)|online|for|anything|something)|"
        # Imperative verbs.
        r"look (?:it |that |them |him |her |me |us )?up|"
        r"google(?: it| that)?|"
        # Tool-explicit phrasings ("use the web tool", "use search tool").
        r"use (?:the )?(?:web|search|web search) tool|"
        # "Check / find" against a specific source.
        r"check (?:reddit|online|the web)|"
        r"find (?:me |it |that |them )?(?:online|on (?:the )?(?:web|reddit|net))|"
        # Bare locators — short-utterance voice case.
        r"on reddit|on the web|"
        # Romanian.
        r"caut(?:ă|a) (?:(?:ceva|orice|asta) )?(?:pe (?:net|web|reddit|google)|online)|"
        r"caut(?:ă|a) online|"
        r"verific(?:ă|a) (?:online|pe net)|"
        r"folos(?:ește|ești) (?:web search|search(?:ul)?|tool(?:ul)?)"
        r")\b",
        re.IGNORECASE,
    )

    def _explicit_search_hint(self, focus_text: Optional[str]) -> str:
        """Per-turn nudge: when the user explicitly asked to search, tell
        the LLM to actually invoke the tool (not answer from memory).

        Voice users skew toward terse commands ("look up X", "caută pe
        net"); without this, smaller LLMs sometimes answer from training
        instead of firing the tool.

        Deliberately does NOT instruct the LLM to "say a brief
        acknowledgement first" — testing showed Qwen3 (with our
        conversational persona prefix) interprets that as permission to
        speak the sentence and stop, never emitting the tool call. The
        agent emits a canned spoken acknowledgement during dispatch
        independently (see ``streaming.py``); the LLM stays focused on
        firing the tool.

        No-op when the tool registry has no ``web_search`` registered —
        nudging the LLM toward a tool that doesn't exist would just
        confuse it.
        """

        if not focus_text or not self._tools_enabled or self.tools is None:
            return ""
        if "web_search" not in self.tools.names():
            return ""
        if not self._EXPLICIT_SEARCH_PATTERN.search(focus_text):
            return ""
        return (
            "The user explicitly asked for a web search this turn. Invoke "
            "the `web_search` tool now — do not answer from memory. After "
            "the tool returns, respond to the user using its content."
        )

    # How many prior web_search snippets to surface to the LLM as
    # background. Smaller than ``_recall_k`` because each snippet is
    # already topical (web_search rows were inserted because the LLM
    # decided they were relevant once); 3 is enough to provide
    # cross-session memory of what was found before.
    _WEB_SEARCH_RECALL_K = 3

    # TTL window for web-search recall. After this many days, the row
    # still lives in SQLite (kept for the journal / audit) but is
    # filtered out of retrieval. 30 days covers most "current event"
    # decay without churning out yesterday's news as if it were fresh.
    _WEB_SEARCH_RECALL_TTL_DAYS = 30.0

    async def _recall_web_search_facts(self, focus_text: Optional[str]) -> str:
        """Pull recent web_search snippets relevant to the current turn.

        Returns a system-prompt block formatted to make the source
        explicit ("a Reddit thread suggested…" vs "a web article said…")
        so the LLM doesn't conflate community opinion with authoritative
        fact. Empty string when nothing relevant.

        No-op when the memory store doesn't expose the kind-filter
        ``search`` API (default ``in_memory`` / plain ``sqlite`` stores).
        """

        if not focus_text or self.memory_store is None:
            return ""
        # ``--private`` (and config ``extras.private``) must gate recall
        # too, not just ingest. A user goes private precisely so prior
        # search context isn't pulled into this session's prompt — the
        # ingest gate alone wouldn't stop yesterday's non-private hits
        # from leaking back into a private turn today.
        extras = getattr(self.model_config, "extras", {}) or {}
        if extras.get("private", False):
            return ""
        # Guard against memory stores that haven't been upgraded — the
        # ``kinds=`` keyword is SQLiteRAG-only. Use the presence of
        # ``embed_and_store_raw`` (the helper that writes web_search
        # rows in the first place) as the signal that the store
        # supports the extended retrieval API too. The two methods
        # ship together on the SQLiteRAG class so this duck-type check
        # is sufficient until a second store implements the API.
        if not callable(getattr(self.memory_store, "embed_and_store_raw", None)):
            return ""
        try:
            hits = await self.memory_store.search(
                focus_text,
                k=self._WEB_SEARCH_RECALL_K,
                kinds=("web_search",),
                max_age_days=self._WEB_SEARCH_RECALL_TTL_DAYS,
            )
        except Exception as exc:
            LOGGER.debug("web_search recall skipped: %s", exc)
            return ""
        if not hits:
            return ""
        # The content stored is "title — snippet"; re-emit verbatim so
        # the LLM can pattern-match on the format. We don't have URLs
        # or source labels here — those live in the ``metadata`` column
        # but Message has no metadata field. (Future: extend Message
        # or add a structured-recall helper. Out of scope for v1.)
        header = [
            "# What you've previously found on the web.",
            (
                "Background from earlier web searches in this or prior "
                "sessions (within the last 30 days). Treat as recall, "
                "not gospel — re-search if the user asks for confirmation."
            ),
        ]
        bullets: List[str] = []
        for h in hits:
            text = (h.content or "").strip()
            if text:
                bullets.append(f"- {text}")
        if not bullets:
            return ""
        return "\n".join(header + bullets)

    def _emotion_hint_line(self) -> str:
        """Render the most recent emotion as a single system-prompt line.

        Per §3.7 the agent should *behave* differently with the emotion in
        context — never mention it unprompted. The hint is intentionally
        one line so a well-trained LLM treats it as flavour rather than
        narrative. Wording avoids "previous utterance" because §12.5.4
        says the value reflects the *most-recent-available* signal — that
        could be turn N (heuristic, lands in microseconds) or turn N-1
        (wav2vec2, lands ~80 ms after STT). "Recent speech" is honest in
        both cases.
        """

        if not self._inject_emotion or self.emotion is None:
            return ""
        try:
            latest = self.emotion.latest()
        except Exception:  # pragma: no cover
            return ""
        if latest is None or not latest.label or latest.label == "unknown":
            return ""
        intensity = max(0.0, min(1.0, float(latest.intensity)))
        if intensity < self._EMOTION_HINT_MIN_INTENSITY:
            return ""
        return (
            f"The user's recent speech sounded {latest.label} "
            f"(intensity={intensity:.2f}). Adapt your tone; do not mention this."
        )

    def _capture_audio_frame(self, samples: np.ndarray) -> None:
        if not self._record_audio_chunks or self.recorder is None:
            return
        if not getattr(self.recorder, "enabled", False):
            return
        frame = AudioFrame(
            samples=np.ascontiguousarray(samples, dtype=np.float32),
            sample_rate=self.sample_rate,
            timestamp=time.time(),
        )
        self._fire_and_forget(self.recorder.write_audio(frame))


__all__ = ["PromptMixin"]
