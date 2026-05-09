"""Hybrid voice agent — composed from per-concern mixins.

This module is a thin facade. All behaviour lives in
``voice_agent/orchestrator/`` (lifecycle, listen loop, streaming, TTS
state, prompt building, persona assembly, reflections); this file
just declares ``HybridVoiceAgent`` as the MRO-composed class and
holds its ``__init__`` (the only state-bearing method).

History: the agent was a 3 000-line monolith for a long time. The
split was done as a behaviour-preserving refactor — every method
moved verbatim into the mixin where its concern lives. Hot-path
latency is unchanged. The companion ``AGENT_INTERNALS.md``
invariants (§3 / §4 / §5) all still hold; each file's docstring
points at the relevant section.

Latency note: this refactor itself is **zero impact**. The new
``agent.eou_provider="silero"`` config knob (default ``"energy"``)
is the only behavioural change; documented in ``listen_loop.py``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import warnings
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Optional

import numpy as np

from voice_agent.config import ModelConfig
from voice_agent.memory import ConversationMemory
from voice_agent.orchestrator import (
    LifecycleMixin,
    ListenLoopMixin,
    PersonaMixin,
    PromptMixin,
    ReflectionsMixin,
    StreamingMixin,
    TTSStateMixin,
)
from voice_agent.orchestrator.lifecycle import _truthy

LOGGER = logging.getLogger(__name__)


class HybridVoiceAgent(
    LifecycleMixin,
    ListenLoopMixin,
    PromptMixin,
    StreamingMixin,
    TTSStateMixin,
    PersonaMixin,
    ReflectionsMixin,
):
    """Coordinate audio I/O, perceptual modules, and conversation flow.

    The class is the composition root; every concern is implemented in a
    mixin under ``voice_agent.orchestrator``. State lives here in
    :meth:`__init__` only — mixins read/write ``self.<state>``.

    See ``AGENT_INTERNALS.md`` for the runtime invariants. Each mixin's
    module docstring quotes the relevant section.
    """

    # Cap on a single utterance's aggregator before forced rotation
    # (older mic frames get popped). 15 seconds is long enough for any
    # reasonable user turn while bounding peak memory; STT also has its
    # own 30-s ceiling that never fires in practice with this guard.
    _MAX_UTTERANCE_S: float = 15.0

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config or ModelConfig()

        self.sample_rate = 16000
        self.chunk_duration = 0.1
        self.chunk_size = int(self.sample_rate * self.chunk_duration)

        agent_settings = self._extract_agent_settings(model_config)
        self.energy_threshold = self._resolve_float(
            "VOICE_AGENT_ENERGY_THRESHOLD", agent_settings.get("energy_threshold"), 0.015
        )
        self.silence_timeout = 0.4
        base_min_duration = float(os.getenv("VOICE_AGENT_MIN_UTTERANCE_DURATION", "0.3"))
        self.interrupt_min_duration = float(agent_settings.get("interrupt_min_duration", 1.0))
        self.post_speech_grace = float(agent_settings.get("post_speech_grace", 0.5))
        self.min_utterance_duration = max(base_min_duration, self.interrupt_min_duration)
        self.energy_multiplier = float(os.getenv("VOICE_AGENT_ENERGY_MULTIPLIER", "3.0"))
        self.ambient_alpha = float(os.getenv("VOICE_AGENT_AMBIENT_ALPHA", "0.05"))
        self._ambient_energy: Optional[float] = None
        # Snapshot of ambient energy taken at TTS start, restored on the
        # post-TTS flush. Without it, the flush would zero ambient and the
        # first chunk processed after the flush — typically the user's
        # reply already in progress — becomes the new baseline, sending
        # the dynamic threshold above normal speech RMS and silently
        # dropping the head of the sentence.
        self._pre_tts_ambient: float = self.energy_threshold
        self.duplicate_window = float(os.getenv("VOICE_AGENT_DUPLICATE_WINDOW", "2.0"))

        # End-of-utterance detection. ``"energy"`` (default) finalises
        # after ``silence_timeout + post_speech_grace`` (~0.9 s) of
        # below-threshold audio — robust but slow. ``"silero"`` polls
        # the loaded Silero VAD on each chunk and finalises after
        # ``eou_hangover_s`` (default 0.3 s) of consecutive non-speech
        # predictions — saves ~400-600 ms per turn. The during-TTS
        # branch (barge-in detection) stays on energy in either mode.
        # See orchestrator/listen_loop.py for the integration point.
        eou_pref = (
            os.getenv("VOICE_AGENT_EOU_PROVIDER")
            or agent_settings.get("eou_provider")
            or "energy"
        )
        self.eou_provider = str(eou_pref).strip().lower() or "energy"
        if self.eou_provider not in {"energy", "silero"}:
            LOGGER.warning(
                "unknown eou_provider %r; falling back to 'energy'",
                self.eou_provider,
            )
            self.eou_provider = "energy"
        self.eou_hangover_s = self._resolve_float(
            "VOICE_AGENT_EOU_HANGOVER_S",
            agent_settings.get("eou_hangover_s"),
            0.3,
        )

        self._last_user_text: Optional[str] = None
        self._last_user_timestamp = 0.0
        self._last_response_text: Optional[str] = None
        self._last_response_timestamp = 0.0

        env_limit = os.getenv("VOICE_AGENT_MEMORY_CHAR_LIMIT")
        memory_limit = int(float(env_limit)) if env_limit else int(self.model_config.memory.max_chars)
        self._memory_limit = memory_limit
        # Stash agent_settings on self so the layered-prompt helpers can
        # read the persona-core path without re-extracting from the model
        # config every time.
        self._agent_settings = agent_settings
        # Build the layered system prompt: persona core (immutable) +
        # agent beliefs + user profile + relationship memo. See
        # ``_assemble_system_prompt`` for the full layering rule.
        system_prompt = self._assemble_system_prompt()
        # Working set — fast in-process mirror used to feed the LLM each turn.
        # The ``MemoryStore`` provider below is the durable layer; we re-hydrate
        # the working set from it on boot.
        self.memory = ConversationMemory(max_chars=memory_limit, system_prompt=system_prompt)
        # How many semantically-relevant past turns to inject into each
        # LLM call alongside the rolling window. Lives on the typed
        # MemoryConfig now (used to be in ``extras``); the agent reads
        # the typed field so a future refactor can't silently drop it.
        try:
            self._recall_k = int(self.model_config.memory.recall_k)
        except (TypeError, ValueError, AttributeError):
            self._recall_k = 3
        self._record_audio_chunks = bool(agent_settings.get("record_audio_chunks", False))

        # Providers — loaded lazily inside `run()` because their setup is async.
        self.transport: Any = None
        self.vad: Any = None
        self.stt: Any = None
        self.tts: Any = None
        self.llm: Any = None
        self.memory_store: Any = None
        self.recorder: Any = None
        self.graph: Any = None
        self.graph_extractor: Any = None
        self._inject_graph: bool = False
        self._extract_graph: bool = False
        self.emotion: Any = None
        self._inject_emotion: bool = False
        # Speaker verifier (opt-in via ``speaker.provider`` in config).
        # NullSpeakerVerifier (default) accepts every utterance —
        # behaviorally identical to no verifier. Real providers (ecapa
        # via speechbrain) gate STT on cosine vs an enrolled centroid.
        # ``_speaker_enabled`` defaults to False here so a partial-
        # boot path (where ``_load_providers`` errors out before
        # setting it) silently skips verification rather than raising
        # AttributeError on every utterance — at the cost of failing
        # closed (verification disabled) instead of failing loud.
        self.speaker: Any = None
        self._speaker_enabled: bool = False
        self._last_utterance: Optional[np.ndarray] = None
        self.vision: Any = None
        self._inject_vision: bool = False
        self._vision_enabled: bool = False
        self._vision_indicator_path: Optional[Path] = None
        self.tools: Any = None
        self._tools_enabled: bool = False

        # Audio buffer + Python fallback bookkeeping (resolved during setup).
        self.audio_buffer: Any = None
        self.rust_available: bool = False
        self.tts_executor: Optional[ThreadPoolExecutor] = None
        # Per-turn FSM. Owns the ``SPEAKING`` truth — the legacy
        # ``_tts_playing`` boolean is now a property derived from
        # ``self._turn_state.current is TurnState.SPEAKING`` (see
        # TtsStateMixin). One source of truth for the most-read flag
        # in the audio path; subscribers (turn_timing, future
        # idle scheduler / proactive injection) attach here.
        from voice_agent.orchestrator.turn_state import TurnStateMachine
        from voice_agent.orchestrator.turn_timing import TurnTimingTracker

        self._turn_state = TurnStateMachine()
        # Per-turn latency tracker. Subscribes to FSM transitions,
        # emits ``turn.timing_summary`` to the events bus on every
        # return-to-IDLE so the operator gets a structured per-turn
        # latency breakdown in ``voice_agent_data/events/session-*.jsonl``
        # without having to reconcile separate ``llm.first_token`` /
        # ``tts.first_chunk`` events by timestamp.
        self._turn_timing = TurnTimingTracker()
        self._turn_timing_unsubscribe = self._turn_timing.attach(self._turn_state)
        self._pending_tts_flush = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Phase 3 streaming: handle to the in-flight stream task so the
        # streaming-loop thread can cancel it on barge-in. Cleared in the
        # ``finally`` of ``_stream_response``.
        self._stream_future = None
        # Serialize streaming workers so a fast-follow utterance N+1 can't
        # spawn a second ``inference_stream`` concurrently with N's
        # still-cleaning-up consumer (XTTS forward passes are not
        # re-entrant; the GPT KV cache + transformer state are not safe
        # to share). Worker N+1's `_stream_response` blocks here briefly
        # until N exits its finally; the listen loop continues polling
        # because the wait happens on the worker thread, not the loop.
        self._stream_lock = threading.Lock()
        # ``_start_tts_playback`` and ``_finish_tts_playback`` mutate
        # ``_tts_playing``, audio-buffer state, and pygame mixer state.
        # With streaming dispatched to a worker thread, the listen loop
        # can call ``_finish_tts_playback("interrupt")`` while the worker
        # is calling ``_finish_tts_playback("completed")`` from its
        # finally — the early-out check on ``_tts_playing`` was a TOCTOU
        # race. Re-entrant lock so ``_start_tts_playback`` can call into
        # ``_finish_tts_playback("pre_tts")`` without deadlocking.
        self._tts_lock = threading.RLock()
        # Worker handle for the active streaming consumer thread (None
        # when no streaming is in flight). Tracked so shutdown can
        # ``join`` it before tearing down providers; the reference is
        # set/cleared under ``_stream_lock``.
        self._stream_worker: Optional[threading.Thread] = None

        # Approx session-start timestamp; surfaced in journal frontmatter.
        self._session_started_at: datetime = datetime.now(timezone.utc)

        # Session-end handlers walked by ``run()``'s ``finally`` block
        # before ``_teardown_providers`` runs (so ``self.llm`` is still
        # alive). Each handler is a bound method that self-gates on its
        # own ``enabled`` config flag. Two real callers today (journal +
        # profile); escalate to a Protocol if a third lands.
        # Order matters. Beliefs and memo run BEFORE the user profile
        # update so the agent's self-reflection isn't contaminated by
        # today's freshly-rewritten user-profile JSON; the model should
        # be thinking "what did I notice about myself" without being
        # primed on "what I now know about them." Profile then runs.
        # Consolidation runs LAST so it operates on the post-update
        # files. Each handler is gated on its own ``enabled`` flag and
        # silently no-ops when disabled.
        self._session_end_handlers: List[Callable[[], Awaitable[None]]] = [
            self._write_session_journal,
            self._update_agent_beliefs,
            self._update_relationship_memo,
            self._update_user_profile,
            self._consolidate_persona,
        ]

    # --- Setup helpers (used by ``__init__``) ---------------------------

    @staticmethod
    def _extract_agent_settings(cfg: Optional[ModelConfig]) -> dict:
        extras = getattr(cfg, "extras", {}) if cfg else {}
        agent_settings = extras.get("agent", {}) if isinstance(extras, dict) else {}
        return agent_settings if isinstance(agent_settings, dict) else {}

    @staticmethod
    def _resolve_float(env_name: str, cfg_value: Any, default: float) -> float:
        env_value = os.getenv(env_name)
        if env_value is not None:
            return float(env_value)
        if cfg_value is not None:
            return float(cfg_value)
        return default


# Backwards-compat: callers still import ``RUST_AVAILABLE`` from agent.py.
def _detect_rust_audio() -> bool:
    if _truthy(os.getenv("VOICE_AGENT_FORCE_PYTHON_AUDIO")):
        return False
    try:
        import audio_processor  # type: ignore # noqa: F401

        return True
    except ImportError:
        return False


RUST_AVAILABLE = _detect_rust_audio()


__all__ = ["HybridVoiceAgent", "RUST_AVAILABLE"]
