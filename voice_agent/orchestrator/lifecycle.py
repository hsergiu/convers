"""Provider lifecycle + run loop for ``HybridVoiceAgent``.

Owns:

* ``_load_providers`` — resolves every perceptual stage (transport,
  VAD, STT, TTS, LLM, memory, recorder, graph, emotion, vision,
  event sink) through the registry and wires their typed config.
* ``_teardown_providers`` — symmetric shutdown.
* ``_free_vram_for_reflections`` — session-end VRAM dance: tear down
  TTS+STT, prewarm LLM at full GPU residency for the reflection burst.
* ``run`` — the synchronous boot sequence + the full session-end
  choreography (worker join, reflections, teardown).
* Helper ``_LoopThread`` and small utilities (``_truthy``,
  ``_fire_and_forget`` / ``_log_fire_and_forget_exception``).

Latency note: lifecycle code runs once at boot / once at shutdown.
Hot-path latency is unaffected; the only on-line concern is
``_load_providers`` which is part of cold-start and unchanged.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from voice_agent import events as events_bus
from voice_agent.contracts.types import Message
from voice_agent.registry import load_provider

LOGGER = logging.getLogger(__name__)


def _truthy(env_value: Optional[str]) -> bool:
    return (env_value or "").lower() in {"1", "true", "yes"}


def _log_fire_and_forget_exception(future) -> None:
    try:
        exc = future.exception()
    except Exception:  # pragma: no cover - future never resolved
        return
    if exc is None:
        return
    LOGGER.warning("background task failed: %r", exc)


class _LoopThread:
    """Run an asyncio event loop in a background thread.

    The Phase 2 refactor will move the orchestrator itself onto this loop;
    today it exists only so blocking conversation code can drive async
    providers (``stt.transcribe``, ``llm.complete``) via
    ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._thread = threading.Thread(target=self._run, name="voice-agent-loop", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=2)


class LifecycleMixin:
    """Provider load/teardown + the synchronous ``run()`` lifecycle."""

    @staticmethod
    def _build_llm_cfg(llm_cfg, provider: str) -> dict:
        """Translate ``LLMConfig`` into the dict shape each provider expects.

        Provider-aware filtering: only the legacy ``ollama`` provider gets
        the Ollama-shaped typed fields (``request_url`` defaulting to the
        Ollama URL, ``request_payload`` carrying ``{"model": "llama3:8b"}``,
        ``priority_models``). Forwarding those defaults to OpenAI-style
        providers used to leak silently — a config that omits the OpenAI
        ``model`` field would have fallen through to ``request_payload.model``
        and quietly resolved to ``llama3:8b``. We hard-partition instead:

        - ``ollama``: typed fields + extras + common fields.
        - ``openai_compat`` / ``llamacpp_openai`` / future OpenAI-style:
          extras (``base_url``, ``model``, ``extra_payload``) + common
          fields (``timeout``, ``headers``). The Ollama-shaped defaults
          do not flow through.
        - ``routing``: the nested ``routing`` block + ``backends`` only.
        """

        if provider == "routing":
            routing = dict(llm_cfg.routing or {})
            routing.setdefault("backends", llm_cfg.backends or {})
            return routing
        extras = getattr(llm_cfg, "extras", None) or {}
        common = {
            **extras,
            "timeout": llm_cfg.timeout,
            "headers": llm_cfg.headers,
        }
        if provider == "ollama":
            return {
                **common,
                "request_url": llm_cfg.request_url,
                "request_payload": llm_cfg.request_payload,
                "priority_models": llm_cfg.priority_models,
            }
        return common

    async def _load_providers(self) -> None:
        cfg = self.model_config

        # Transport setup() only records configuration; ``bring_up`` runs on
        # the main thread (see ``run``) so the Rust unsendable AudioBuffer
        # is owned by the streaming-loop thread that uses it.
        #
        # Provider is config-driven: ``cfg.transport.provider`` ("local" or
        # "browser"). Transport-specific fields (host/port/cert_dir for the
        # browser path) flow through unchanged; the local transport ignores
        # the extras.
        transport_cfg: Dict[str, Any] = {
            "sample_rate": self.sample_rate,
            "chunk_duration": self.chunk_duration,
        }
        for _key, _value in dataclasses.asdict(cfg.transport).items():
            if _key in ("provider", "extras"):
                continue
            transport_cfg[_key] = _value
        transport_cfg.update(cfg.transport.extras)
        self.transport = await load_provider(
            "transport", cfg.transport.provider or "local", transport_cfg
        )

        vad_cfg = {"onnx": cfg.vad.onnx}
        self.vad = await load_provider("vad", cfg.vad.provider or "silero", vad_cfg)

        stt_provider = cfg.stt.provider
        if stt_provider in (None, "", "auto"):
            stt_provider = "faster_whisper"
        # Mirror the TTS extras-merge pattern (§2): top-level typed fields
        # win over anything the user dumps into `extras`, so a user can't
        # accidentally override `model_name` while still being able to add
        # provider-specific keys like `transcribe_options`.
        stt_cfg = {
            **cfg.stt.extras,
            "model_name": cfg.stt.model_name,
            "device": cfg.stt.device,
            "compute_type": cfg.stt.compute_type,
        }
        self.stt = await load_provider("stt", stt_provider, stt_cfg)

        tts_provider_alias = (cfg.tts.provider or "coqui").lower()
        if tts_provider_alias in {"coqui-tts", "coqui_tts", "coqui"}:
            tts_provider = "coqui"
        else:
            tts_provider = tts_provider_alias
        # Merge ``extras`` so provider-specific keys (xtts.speaker,
        # xtts.language, xtts.voice_path, piper.voice_path, ...) reach
        # the provider's setup. Top-level keys win over extras to keep
        # the dataclass-typed fields authoritative.
        tts_cfg: Dict[str, Any] = {
            **cfg.tts.extras,
            "model_name": cfg.tts.model_name,
            "use_gpu": cfg.tts.use_gpu,
        }
        self.tts = await load_provider("tts", tts_provider, tts_cfg)

        llm_provider = cfg.llm.provider or "ollama"
        llm_cfg = self._build_llm_cfg(cfg.llm, llm_provider)
        self.llm = await load_provider("llm", llm_provider, llm_cfg)

        memory_provider = cfg.memory.provider or "in_memory"
        # Merge ``extras`` first, then overlay typed fields so the
        # dataclass schema always wins on collision. Provider-specific
        # keys like sqlite_rag's ``embedder`` block live in extras.
        memory_cfg: Dict[str, Any] = {
            **cfg.memory.extras,
            "path": cfg.memory.path,
            "max_chars": self._memory_limit,
            "system_prompt": (self.memory.system_prompt or None),
            "recall_min_similarity": cfg.memory.recall_min_similarity,
            "recall_k": cfg.memory.recall_k,
            "recall_hybrid": cfg.memory.recall_hybrid,
        }
        self.memory_store = await load_provider("memory", memory_provider, memory_cfg)

        recorder_alias = (cfg.recorder.provider or "auto").lower()
        if recorder_alias == "auto":
            recorder_provider = "local_files" if cfg.recorder.enabled else "null"
        else:
            recorder_provider = recorder_alias
        recorder_cfg = {
            "enabled": cfg.recorder.enabled,
            "root": cfg.recorder.root,
            "segment_interval_s": cfg.recorder.segment_interval_s,
            "sample_rate": cfg.recorder.sample_rate,
            "pause_indicator_path": cfg.recorder.pause_indicator_path,
        }
        self.recorder = await load_provider("recorder", recorder_provider, recorder_cfg)

        graph_provider = (cfg.graph.provider or "null").lower()
        graph_cfg = {"path": cfg.graph.path}
        self.graph = await load_provider("graph", graph_provider, graph_cfg)
        # Extractor only matters when the graph is real; the null store no-ops.
        self._inject_graph = bool(cfg.graph.inject and graph_provider != "null")
        self._extract_graph = bool(cfg.graph.extract and graph_provider != "null")
        if self._extract_graph:
            from voice_agent.services.graph.extraction import GraphExtractor

            self.graph_extractor = GraphExtractor(
                llm=self.llm,
                graph=self.graph,
                enabled=True,
            )

        emotion_provider = (cfg.emotion.provider or "null").lower()
        emotion_cfg = {
            "model_name": cfg.emotion.model_name,
            "device": cfg.emotion.device,
        }
        self.emotion = await load_provider("emotion", emotion_provider, emotion_cfg)
        self._inject_emotion = bool(cfg.emotion.inject and emotion_provider != "null")

        # Speaker verifier (opt-in). The ``null`` provider is the
        # always-accept default; ``ecapa`` requires speechbrain. The
        # ``enabled`` flag separately gates whether the listen-loop
        # actually CALLS the verifier — even with provider=ecapa, if
        # ``enabled=False`` the integration short-circuits to
        # always-accept (see ``listen_loop._verify_speaker``).
        speaker_provider = (cfg.speaker.provider or "null").lower()
        speaker_cfg = {
            "enabled": cfg.speaker.enabled,
            "threshold": cfg.speaker.threshold,
            "centroid_path": cfg.speaker.centroid_path,
            "enrollment_path": cfg.speaker.enrollment_path,
            **cfg.speaker.extras,
        }
        self.speaker = await load_provider(
            "speaker", speaker_provider, speaker_cfg
        )
        self._speaker_enabled = bool(
            cfg.speaker.enabled and speaker_provider != "null"
        )

        vision_provider = (cfg.vision.provider or "null").lower()
        # Privacy floor (§3.8 / §16.2): a non-null provider only activates
        # when ``vision.enabled`` is also True. Without that the provider
        # loads but its setup short-circuits and the agent never asks it
        # for keyframes. The indicator file matches the recorder's
        # privacy posture from §15.6 — touch on enable, remove on
        # teardown, watchable from any UI layer.
        self._vision_enabled = bool(cfg.vision.enabled and vision_provider != "null")
        vision_cfg = {
            "enabled": self._vision_enabled,
            "backend": cfg.vision.backend,
            "model": cfg.vision.model,
            "base_url": cfg.vision.base_url,
            "api_key_env": cfg.vision.api_key_env,
            "fps": cfg.vision.fps,
        }
        self.vision = await load_provider("vision", vision_provider, vision_cfg)
        self._inject_vision = bool(cfg.vision.inject and self._vision_enabled)
        if self._vision_enabled and cfg.vision.indicator_path:
            self._vision_indicator_path = Path(cfg.vision.indicator_path).expanduser()
            try:
                self._vision_indicator_path.parent.mkdir(parents=True, exist_ok=True)
                self._vision_indicator_path.touch(exist_ok=True)
            except OSError as exc:  # pragma: no cover - permissions
                LOGGER.debug("vision indicator touch failed: %s", exc)

        # Event sink — bound at module level so any caller (agent, transport,
        # FastAPI handlers, user-annotation HTTP) can `events_bus.emit(...)`
        # without an explicit reference.
        #
        # Privacy floor (§15.6 / §16.4): `enabled=False` forces the null
        # sink regardless of the configured provider name. The user has
        # to flip BOTH `enabled` AND a non-null `provider` to actually
        # capture events. Matches the recorder/journal/profile pattern.
        event_sink_provider = (cfg.event_sink.provider or "null").lower()
        if not cfg.event_sink.enabled:
            event_sink_provider = "null"
        event_sink_cfg = {"path": cfg.event_sink.path, **cfg.event_sink.extras}
        self.event_sink = await load_provider("event_sink", event_sink_provider, event_sink_cfg)
        events_bus.init(self.event_sink)
        events_bus.emit(
            "server", "session.start",
            transport=self.transport.name, sample_rate=self.sample_rate,
            sink=self.event_sink.name,
        )

        self._build_tool_registry()

        # Re-hydrate the working set from the persistent store. Avoids the
        # "first turn after restart has no context" footgun without putting
        # the persistence read on every hot-path call.
        #
        # Ordering invariant: this ``await`` MUST complete before any user
        # turn enters the conversation loop. Today that's guaranteed because
        # ``run`` waits on ``_load_providers().result()`` synchronously
        # before starting ``_run_streaming_loop``. If a future refactor
        # makes provider setup itself produce events, restore must move
        # under a "restore complete" gate to avoid double-appending the
        # working set.
        try:
            restored = await self.memory_store.recent(self._memory_limit)
        except Exception as exc:  # pragma: no cover - storage edge case
            LOGGER.warning("memory restore failed: %s", exc)
            restored = []
        for msg in restored:
            if msg.role == "user":
                self.memory.add_user(msg.content)
            elif msg.role == "assistant":
                self.memory.add_assistant(msg.content)
            elif msg.role == "system":
                self.memory.add_system(msg.content)
        if restored:
            LOGGER.info("🧠 restored %d turn(s) from %s", len(restored), self.memory_store.name)

        LOGGER.info(
            "🧩 providers ready → transport:%s vad:%s stt:%s tts:%s llm:%s mem:%s rec:%s graph:%s%s emo:%s vis:%s%s (rust=%s)",
            self.transport.name,
            self.vad.name,
            self.stt.name,
            self.tts.name,
            self.llm.name,
            self.memory_store.name,
            self.recorder.name + ("[on]" if self.recorder.enabled else "[off]"),
            self.graph.name,
            "[ext]" if self._extract_graph else "",
            self.emotion.name,
            self.vision.name,
            "[on]" if self._vision_enabled else "[off]",
            self.rust_available,
        )

    async def _teardown_providers(self) -> None:
        # Order matters for two reasons: (1) the recorder rotates / closes
        # its WAV writer in teardown — do it before the transport stops
        # producing frames; (2) the memory store should flush after the
        # recorder so any final write_event landed.
        # Tool registry holds an httpx client; close before LLM teardown
        # so shared connection pools don't get leaked when the loop stops.
        if self.tools is not None:
            try:
                await self.tools.teardown()
            except Exception:  # pragma: no cover
                LOGGER.debug("tool registry teardown failed", exc_info=True)
            self.tools = None
            self._tools_enabled = False

        # Clear the vision indicator first so any UI layer sees the
        # camera-active light go off before the slower teardowns finish.
        if self._vision_indicator_path is not None:
            try:
                if self._vision_indicator_path.exists():
                    self._vision_indicator_path.unlink()
            except OSError:  # pragma: no cover
                LOGGER.debug("vision indicator unlink failed", exc_info=True)

        # Emit session.end FIRST (so it lands in the file), then unbind
        # the bus so any late emits from other threads no-op cleanly
        # instead of hitting a half-closed sink. Sink itself tears down
        # last, after the queue has drained.
        try:
            events_bus.emit("server", "session.end", reason="teardown")
        except Exception:
            pass
        try:
            events_bus.shutdown()
        except Exception:
            pass

        for provider in (
            self.recorder,
            self.memory_store,
            self.graph,
            self.emotion,
            self.vision,
            self.llm,
            self.tts,
            self.stt,
            self.vad,
            self.transport,
            getattr(self, "event_sink", None),
        ):
            if provider is None:
                continue
            try:
                await provider.teardown()
            except Exception:  # pragma: no cover - shutdown best-effort
                LOGGER.debug(
                    "teardown failed for %s",
                    getattr(provider, "name", provider),
                    exc_info=True,
                )
        if self.tts_executor is not None:
            self.tts_executor.shutdown(wait=False)
            self.tts_executor = None

    async def _free_vram_for_reflections(self) -> None:
        """Tear down TTS+STT and ping the LLM before the reflection burst.

        Called once at session-end before the reflection handler loop.
        Tearing down XTTS (~5 GB) and Whisper (~1.5 GB) releases their
        GPU buffers and CUDA workspace, which mainly helps long-context
        reflection handlers whose KV cache pressure would otherwise compete
        with the VAD/transient buffers held by those services.

        ``prewarm_for_reflections`` then does provider-specific work:

        - Ollama: triggers a model reload at ``num_gpu=-1`` (all layers on
          GPU). Pays ~7 s for ~2-3× faster handler throughput; only useful
          when the LLM was running under a partial-offload cap during the
          live conversation.
        - llama.cpp / llama-server (current default): a single-token POST
          that keeps the connection / KV cache warm. Residency is FIXED
          at load time via ``--n-cpu-moe``, so there is NO reload path —
          the prewarm is a no-op for throughput and only matters for the
          first-call latency. Reflections run at the same tok/s as live
          conversation.
        - Cloud LLMs / no-knob providers: default no-op.

        Idempotent against the regular ``_teardown_providers`` pass that
        runs after the handlers — XTTS/Whisper teardown sets internal
        refs to ``None`` and tolerates a second call. After teardown
        we ALSO null ``self.tts`` / ``self.stt`` so any future code path
        that does ``if self.tts is not None: self.tts.synth_…`` skips
        cleanly instead of dereferencing a gutted provider object.
        """
        for prov, attr_name, label in (
            (self.tts, "tts", "TTS"),
            (self.stt, "stt", "STT"),
        ):
            if prov is None:
                continue
            try:
                await prov.teardown()
                LOGGER.info("📦 freed %s VRAM for reflection burst", label)
            except Exception:  # pragma: no cover
                LOGGER.debug(
                    "early teardown of %s before reflection burst failed",
                    label, exc_info=True,
                )
            # Null the agent's reference so subsequent ``is not None``
            # guards correctly skip the gutted provider — the object
            # itself still exists but its model handles are released.
            setattr(self, attr_name, None)
        if self.llm is not None:
            try:
                # ``prewarm_for_reflections`` for Ollama triggers a model
                # reload (num_gpu=-1). On a cold disk + busy GPU that
                # POST can run 10-15 s. Bound it so it can't blow past
                # the agent's outer 20 s ceiling on this whole pass —
                # without this, the httpx call would still be running
                # when handler #1 fires its own ``complete()``, and the
                # two would serialize against the same Ollama model
                # state instead of overlapping with our budget.
                await asyncio.wait_for(
                    self.llm.prewarm_for_reflections(), timeout=15.0
                )
            except asyncio.TimeoutError:
                LOGGER.warning(
                    "LLM prewarm_for_reflections exceeded 15 s; "
                    "reflections will run at the live num_gpu cap"
                )
            except Exception:  # pragma: no cover
                LOGGER.debug(
                    "LLM prewarm_for_reflections failed (non-fatal)",
                    exc_info=True,
                )

    def _fire_and_forget(self, coro) -> None:
        """Schedule ``coro`` on the background loop without blocking.

        Used for memory + recorder writes, which must not gate the
        conversation loop. Exceptions are logged via the future's callback
        rather than re-raised.
        """

        loop = self._loop
        if loop is None:
            coro.close()
            return
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        future.add_done_callback(_log_fire_and_forget_exception)

    def run(self) -> None:
        LOGGER.info("🚀 Starting Hybrid Voice Agent...")
        # Pin the session-start timestamp to the moment the loop actually
        # comes up — ``__init__`` may have been called arbitrarily earlier
        # by a caller / test fixture and the journal frontmatter would
        # then misreport when the conversation began.
        self._session_started_at = datetime.now(timezone.utc)
        loop = asyncio.new_event_loop()
        self._loop = loop

        loop_thread = _LoopThread(loop)
        loop_thread.start()

        try:
            future = asyncio.run_coroutine_threadsafe(self._load_providers(), loop)
            future.result()  # propagate setup errors before the conversation loop starts

            # Bring the Rust audio buffer up on *this* (main) thread so the
            # streaming loop owns it — see ``LocalAudioTransport.bring_up``.
            self.transport.bring_up()
            self.audio_buffer = self.transport.raw_buffer()
            self.rust_available = self.transport.is_rust_available()
            if not self.rust_available:
                self.chunk_duration = 0.5
                self.chunk_size = int(self.sample_rate * self.chunk_duration)
            self.tts_executor = (
                None if self.rust_available else ThreadPoolExecutor(max_workers=1)
            )

            LOGGER.info("🦀 Rust acceleration: %s", "✅" if self.rust_available else "❌")
            if self.rust_available:
                self._run_streaming_loop()
            else:
                self._run_blocking_loop()
        except KeyboardInterrupt:
            LOGGER.info("🛑 Interrupted by user")
        except Exception as exc:
            LOGGER.error("❌ Unexpected error: %s", exc)
        finally:
            self._finish_tts_playback(reason="shutdown")
            # Join the streaming worker (if any) so its WebSocket sends
            # finish before the transport is torn down. The worker is a
            # daemon thread — without an explicit join, a mid-flight
            # `play_audio` could race past transport teardown and log
            # "send on closed websocket" noise. Bounded so a hung
            # worker doesn't gate shutdown.
            worker = self._stream_worker
            if worker is not None and worker.is_alive():
                worker.join(timeout=self._SHUTDOWN_WORKER_JOIN_S)
                if worker.is_alive():
                    LOGGER.warning(
                        "streaming worker did not exit within 2s — "
                        "moving on to provider teardown"
                    )
            self._stream_worker = None
            # Free GPU memory held by TTS+STT before running the reflection
            # handler burst. Live conversation runs the LLM with a
            # deliberate ``num_gpu`` cap so transient STT/TTS workspace
            # doesn't OOM (see AGENT_INTERNALS.md §12 "Whisper STT OOM");
            # once we're at session-end and the user is gone, those
            # constraints don't apply. Tearing down XTTS (~5 GB) and
            # Whisper (~1.5 GB) frees the headroom, and ``prewarm_for_
            # reflections`` triggers an Ollama LLM reload at full GPU
            # residency so the 5 reflection handlers run ~2-3× faster.
            # Cost: ~7 s LLM cold-reload; gain: ~150-300 s saved on
            # session-end teardown. ``_teardown_providers`` below is
            # idempotent — calling teardown a second time on already-
            # torn-down TTS/STT is a no-op.
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    self._free_vram_for_reflections(), loop
                )
                fut.result(timeout=20)
            except KeyboardInterrupt:
                # Ctrl-C during the VRAM-free pass must NOT skip the
                # rest of the ``finally`` (handler loop and
                # ``_teardown_providers`` below). ``KeyboardInterrupt``
                # is not an ``Exception`` subclass, so without this
                # branch the bare ``except Exception`` would let the
                # interrupt propagate, leaving httpx/sqlite handles
                # leaked and the loop_thread unstopped.
                LOGGER.info(
                    "VRAM-free pass interrupted; continuing to "
                    "session-end handlers and teardown"
                )
                fut.cancel()
            except Exception:  # pragma: no cover
                LOGGER.debug("session-end VRAM-free pass failed", exc_info=True)
            # Run session-end handlers (journal, profile update, …) BEFORE
            # provider teardown so ``self.llm`` is still alive for the
            # reflection calls. The wrapper above enforces the per-handler
            # timeout cooperatively (cancelling the coroutine, not just
            # ignoring its result), and a second Ctrl-C here is caught so
            # teardown still runs instead of orphaning httpx / sqlite
            # connections.
            # FSM: bracket the entire reflection batch so the timing
            # tracker captures total reflection wall time as a single
            # ``reflecting_ms`` field on the next ``turn.timing_summary``.
            # Permissive adjacency means we transition cleanly from
            # whatever state we were in (typically IDLE). Wrapped in
            # try/except symmetric with the IDLE transition below —
            # a partial test agent without ``_turn_state`` must NOT
            # break the session-end handler dispatch (which is the
            # actual user-data-preserving work in this block).
            from voice_agent.orchestrator.turn_state import TurnState

            try:
                self._turn_state.transition(
                    TurnState.REFLECTING, reason="session-end"
                )
            except Exception:  # pragma: no cover
                LOGGER.debug(
                    "turn_state transition to REFLECTING failed", exc_info=True
                )
            session_end_deadline = time.monotonic() + self._SESSION_END_BUDGET_S
            for handler in self._session_end_handlers:
                fut = asyncio.run_coroutine_threadsafe(
                    self._run_session_end_handler(
                        handler, deadline=session_end_deadline
                    ),
                    loop,
                )
                try:
                    fut.result()
                except KeyboardInterrupt:
                    LOGGER.info(
                        "session-end interrupted; skipping remaining handlers"
                    )
                    fut.cancel()
                    break
                except Exception:  # pragma: no cover - wrapper already logs
                    LOGGER.debug("session-end handler crashed", exc_info=True)
            # FSM: return to IDLE so the timing tracker flushes a
            # ``turn.timing_summary`` with ``reflecting_ms``. Wrapped
            # in try/except so a missing turn_state on a partially
            # constructed agent (mocked test rigs) doesn't break
            # teardown.
            try:
                self._turn_state.transition(TurnState.IDLE, reason="session-end-done")
            except Exception:  # pragma: no cover
                LOGGER.debug("turn_state transition to IDLE failed", exc_info=True)
            try:
                fut = asyncio.run_coroutine_threadsafe(self._teardown_providers(), loop)
                fut.result(timeout=5)
            except Exception:  # pragma: no cover
                LOGGER.debug("teardown failed", exc_info=True)
            loop_thread.stop()
            self._loop = None


__all__ = ["LifecycleMixin", "_LoopThread", "_truthy", "_log_fire_and_forget_exception"]
