"""Turn-state finite state machine.

Currently the agent's per-turn lifecycle is tracked across **implicit**
flags scattered across the codebase: ``_tts_playing`` (TTS state),
``_stream_future`` (LLM streaming in flight), ``_pending_tts_flush``
(post-TTS cooldown), the listen-loop's energy-vs-VAD branching, and the
session-end teardown markers. Adding new features (speaker verification,
idle scheduler, proactive injection, mid-stream self-revision) requires
each one to either query those flags directly (coupling) or add another
flag (entropy).

This module is the substrate that retires both problems. ``TurnState``
enumerates the canonical phases of a turn; ``TurnStateMachine`` is the
thread-safe holder with a documented transitions table, a subscribe /
notify pattern, and ``wait_for`` for the idle-scheduler use case.

**Migration scope on this PR**: the FSM lands as a self-contained
primitive with full test coverage. Existing implicit flags are NOT
migrated — that's a multi-file refactor with real audio-path risk
(``_tts_playing`` is load-bearing for barge-in, see AGENT_INTERNALS.md
§3 / §4) and should be done deliberately, one consumer at a time.

**Wiring path for future PRs** (informational):

* ``listen_loop._handle_utterance`` should call ``transition(INGESTING)``
  on speech-onset, ``transition(VERIFYING)`` after EOU finalises, then
  ``transition(IDLE)`` if speaker verification rejects (see Audio F1).
* ``streaming._stream_response_async`` should drive
  ``transition(DRAFTING)`` at LLM start, ``transition(SPEAKING)`` at
  first audio chunk, ``transition(IDLE)`` at clean finish, and
  ``transition(BARGED)`` on barge-in.
* The idle scheduler subscribes for transitions to/from ``IDLE`` and
  yields its own work on the way out.
* ``_run_reflection`` calls ``transition(REFLECTING)`` at session-end.

Until those land, the FSM is built but un-driven; nothing in the
existing pipeline is affected. The ``turn.state_changed`` event fires
on every transition once driven.
"""

from __future__ import annotations

import logging
import threading
from enum import Enum
from typing import Callable, Dict, List, Optional, Set

LOGGER = logging.getLogger(__name__)


class TurnState(str, Enum):
    """Canonical phases of a single user turn.

    String-valued so the enum serialises cleanly to JSON for the events
    bus and the session JSONL log without per-call ``.value`` accesses.
    """

    IDLE = "idle"
    INGESTING = "ingesting"
    VERIFYING = "verifying"
    TRANSCRIBING = "transcribing"
    DRAFTING = "drafting"
    SPEAKING = "speaking"
    BARGED = "barged"
    REFLECTING = "reflecting"


# Adjacency policy: PERMISSIVE.
#
# An earlier version enumerated strict per-state transition rules. That
# was the right shape for verification but the wrong shape for live
# integration: the audio path has multiple recovery routes (back-to-
# back TTS, error-mid-stream, ``_pending_tts_flush``) where the strict
# adjacency could raise ``InvalidTransition`` from
# ``_start_tts_playback`` / ``_finish_tts_playback``, breaking TTS for
# what is conceptually just an event-log irregularity. Per-the-§3
# invariants the audio path absolutely cannot raise from a mistimed
# state mutation.
#
# This module now allows any state to transition to any state. The
# enum still serves as a closed vocabulary for events bus consumers
# (subscribers, JSONL log, turn_timing); the verification role moves
# to the subscriber pattern (consumers can sanity-check transition
# orderings without that check sitting on the audio-path).
#
# Self-transitions (``transition(current)``) are silent no-ops — no
# event, no subscriber call, no state change. This handles the
# rapid-restart path (``_start_tts_playback`` called while already
# SPEAKING from a prior turn's tail) without spurious bus traffic.
#
# Strict adjacency may return as a separate validating wrapper later;
# for now, the goal is a useful FSM driving real behavior, not a
# correctness checker that crashes the live audio path.
#
# **Deadline for strict-mode wrapper**: land it BEFORE the second
# consumer wires into the FSM (e.g. when ``streaming.py`` starts
# driving DRAFTING/SPEAKING transitions, or when speaker verification
# adds a VERIFYING transition). Adding more state-mutating call
# sites without strict validation is how invariants quietly break.


class InvalidTransition(Exception):
    """Reserved for a future strict-mode wrapper. Not raised today.

    Kept in the public surface so existing tests that assert "invalid
    transitions raise" can be migrated cleanly when the strict
    wrapper lands.
    """


# Subscriber callback signature: (from_state, to_state, reason) -> None.
SubscriberCallback = Callable[[TurnState, TurnState, str], None]


class TurnStateMachine:
    """Thread-safe holder for the current :class:`TurnState`.

    Invariants:

    * Initial state is :attr:`TurnState.IDLE`.
    * All reads and writes hold a single :class:`threading.Lock`.
    * Subscribers are notified **outside** the lock so they can re-enter
      to query state without deadlock.
    * Transitions emit a ``turn.state_changed`` event on the bus so the
      session JSONL log captures the timeline alongside ``llm.first_token``,
      ``llm.confidence``, ``reflection.write``, etc.
    """

    def __init__(self) -> None:
        self._state: TurnState = TurnState.IDLE
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._subscribers: List[SubscriberCallback] = []

    @property
    def current(self) -> TurnState:
        # Lock-free read. ``self._state`` is a single Python attribute
        # bound to an Enum object; under the GIL the read either sees
        # the old reference or the new one, never a torn value. The
        # lock used to be acquired here; profiling showed it added
        # ~hundreds of nanoseconds to every ``_tts_playing`` read in
        # the listen-loop hot path for no correctness gain.
        return self._state

    def transition(self, to: TurnState, *, reason: str = "") -> None:
        """Move to ``to``. Permissive adjacency; never raises.

        Self-transitions (``to == current``) are silent no-ops:
        no event, no subscriber call, no condvar notify. This handles
        rapid-restart paths (e.g. ``_start_tts_playback`` called while
        already SPEAKING) without spurious bus traffic.

        Subscribers fire outside the lock so a callback that reads
        ``current`` (or transitions further) doesn't deadlock.
        """

        with self._lock:
            if self._state is to:
                # Self-transition no-op. Keep the audio path quiet.
                return
            from_state = self._state
            self._state = to
            self._cond.notify_all()
            subs = list(self._subscribers)
        # Emit the bus event BEFORE dispatching subscribers. If a
        # subscriber recursively transitions the FSM (e.g., a session-end
        # subscriber moves IDLE→REFLECTING), the recursive
        # ``turn.state_changed`` event would otherwise arrive on the bus
        # AHEAD of the outer one — corrupting the JSONL timeline's
        # causality. Emitting first preserves the natural order.
        self._emit_state_changed(from_state, to, reason)
        # Subscriber callbacks run outside the lock so a callback that
        # reads ``current`` (or transitions further) doesn't deadlock.
        # Exceptions in callbacks are logged and swallowed so one
        # broken subscriber can't stall the state machine for others.
        for cb in subs:
            try:
                cb(from_state, to, reason)
            except Exception:
                LOGGER.exception("turn_state subscriber raised; continuing")

    _emit_failure_logged: bool = False

    @classmethod
    def _emit_state_changed(
        cls, from_state: TurnState, to: TurnState, reason: str
    ) -> None:
        """Best-effort bus emit; class-level once-flag on failure log.

        Lazy-imports ``voice_agent.events`` to avoid a circular dep at
        module-load time. If the import or emit fails (config bug,
        events_bus refactored, JSONL writer disk-full, …), log a single
        WARNING the first time and silently no-op thereafter — bus
        failures must never break the FSM driving the agent, but
        silent forever-failure was hiding real bugs.
        """

        try:
            from voice_agent import events as events_bus

            events_bus.emit(
                "server", "turn.state_changed",
                from_state=from_state.value,
                to_state=to.value,
                reason=reason or None,
            )
        except Exception as exc:  # pragma: no cover — bus must never break FSM
            if not cls._emit_failure_logged:
                LOGGER.warning(
                    "turn_state events_bus.emit failed; suppressing "
                    "future warnings: %s", exc,
                )
                cls._emit_failure_logged = True

    def subscribe(self, callback: SubscriberCallback) -> Callable[[], None]:
        """Register ``callback`` for every successful transition.

        Returns an unsubscribe function so the caller can unregister
        cleanly (e.g., during teardown). Callbacks see ``(from_state,
        to_state, reason)`` and run outside the lock.
        """

        with self._lock:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._subscribers.remove(callback)
                except ValueError:
                    pass  # already removed

        return _unsubscribe

    def wait_for(
        self,
        state: TurnState,
        *,
        timeout: Optional[float] = None,
    ) -> bool:
        """Block until current state equals ``state``.

        Returns ``True`` on success, ``False`` on timeout. Used by the
        idle scheduler to gate work on ``IDLE`` and yield on the way
        out.
        """

        with self._cond:
            return self._cond.wait_for(
                lambda: self._state == state, timeout=timeout
            )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<TurnStateMachine state={self.current.value}>"


__all__ = ["TurnState", "TurnStateMachine", "InvalidTransition"]
