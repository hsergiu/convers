"""Per-turn timing tracker — the first real consumer of the turn FSM.

Subscribes to :class:`TurnStateMachine` transitions, records the wall-
clock duration spent in each state during a turn, and emits a
``turn.timing_summary`` event each time the FSM returns to ``IDLE``.
That gives the operator a structured per-turn latency breakdown in the
session JSONL log without having to grep individual ``llm.first_token``
/ ``tts.first_chunk`` events and reconcile them by timestamp.

Why this lives separately from the FSM module: the FSM is a pure state
primitive; this is one of its consumers. Future consumers (idle
scheduler, proactive injection, mid-stream self-revision) attach the
same way — subscribe to transitions, do their thing.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, Optional

from voice_agent import events as events_bus
from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

LOGGER = logging.getLogger(__name__)


class TurnTimingTracker:
    """Records per-state durations across a turn; emits a summary on IDLE.

    A turn is the wall-clock interval between two ``IDLE`` states. While
    the FSM is in any non-IDLE state, the tracker accumulates time
    against that state. When the FSM transitions back to ``IDLE``, it
    flushes a single ``turn.timing_summary`` event carrying:

    - ``total_ms``     — total turn duration (entry-to-IDLE)
    - ``ingesting_ms`` — time spent in INGESTING (mic capture)
    - ``verifying_ms``, ``transcribing_ms``, ``drafting_ms``,
      ``speaking_ms``, ``barged_ms``, ``reflecting_ms`` — per-phase
      durations (omitted when zero)
    - ``ended_in_barge`` — bool flag set when the turn passed through
      BARGED before reaching IDLE

    All timings are wall-clock milliseconds, integer. Sub-millisecond
    precision is irrelevant for operator-facing latency analysis.

    Attaches via :meth:`attach`, which returns the FSM unsubscribe
    callable so a teardown path can detach cleanly.
    """

    def __init__(self) -> None:
        # Wall-clock at which the *current* state was entered. ``None``
        # before the first transition; reset to the IDLE→X transition
        # time at the start of each new turn.
        self._state_entered_at: Optional[float] = None
        # Per-state accumulated milliseconds for the current turn.
        # Cleared on every transition to IDLE (after the summary
        # emit). A single dict is reused across turns to avoid
        # per-turn allocation.
        self._phase_ms: Dict[TurnState, int] = {}
        # Wall-clock at which the current turn started (the first
        # transition out of IDLE). Used to compute ``total_ms``
        # without summing per-phase entries.
        self._turn_started_at: Optional[float] = None
        # ``True`` once the current turn has passed through BARGED;
        # cleared at IDLE entry.
        self._barged_this_turn: bool = False

    def attach(self, fsm: TurnStateMachine) -> Callable[[], None]:
        """Subscribe to ``fsm`` transitions; return the unsubscribe."""

        return fsm.subscribe(self._on_transition)

    def _on_transition(
        self,
        from_state: TurnState,
        to_state: TurnState,
        reason: str,
    ) -> None:
        now = time.monotonic()

        # First-ever transition: no prior dwell time, just record entry.
        if self._state_entered_at is None:
            self._state_entered_at = now
            if from_state is TurnState.IDLE and to_state is not TurnState.IDLE:
                self._turn_started_at = now
            return

        # Charge the dwell time of ``from_state`` to its phase bucket.
        # Skip when from_state is IDLE (idle dwell isn't part of any
        # turn's budget).
        if from_state is not TurnState.IDLE:
            dwell_ms = int((now - self._state_entered_at) * 1000)
            self._phase_ms[from_state] = (
                self._phase_ms.get(from_state, 0) + dwell_ms
            )

        if to_state is TurnState.BARGED:
            self._barged_this_turn = True

        # Mark the start of a new turn when leaving IDLE.
        if from_state is TurnState.IDLE and to_state is not TurnState.IDLE:
            self._turn_started_at = now

        # Flush summary when entering IDLE (turn complete).
        if to_state is TurnState.IDLE and self._turn_started_at is not None:
            total_ms = int((now - self._turn_started_at) * 1000)
            payload: Dict[str, object] = {"total_ms": total_ms}
            for state, ms in self._phase_ms.items():
                if ms > 0:
                    payload[f"{state.value}_ms"] = ms
            if self._barged_this_turn:
                payload["ended_in_barge"] = True
            try:
                events_bus.emit("server", "turn.timing_summary", **payload)
            except Exception:  # pragma: no cover — bus must never break tracker
                LOGGER.debug("turn.timing_summary emit failed", exc_info=True)
            # Reset for next turn.
            self._phase_ms.clear()
            self._barged_this_turn = False
            self._turn_started_at = None

        self._state_entered_at = now


__all__ = ["TurnTimingTracker"]
