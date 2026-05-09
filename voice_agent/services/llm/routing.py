"""RoutingLLMProvider — picks local-vs-remote per turn (§16.3).

Wraps two ``LLMProvider`` backends behind a single ``LLMProvider`` Protocol
surface. The default heuristic from `MODULARIZATION_PLAN.md` §16.3:

* Latency-bound turns (short, conversational, voice-only) → **local**.
* "Think hard" / long-context / vision-keyframe-fed turns → **remote**.
* Network-down or API-key-missing → automatic fallback to **local**.

The streaming fallback only fires if the chosen backend has not yet emitted
any tokens — once tokens are on the wire, switching providers mid-response
would duplicate or corrupt the visible transcript.
"""

from __future__ import annotations

import logging
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Pattern

from voice_agent.contracts.llm import LLMProvider
from voice_agent.contracts.types import Completion, Message, Token, Tool
from voice_agent.registry import load_provider, register_provider

LOGGER = logging.getLogger(__name__)

# Default "think hard" trigger words. Override via cfg["think_hard_words"].
_DEFAULT_THINK_HARD = (
    "explain",
    "analyze",
    "compare",
    "calculate",
    "derive",
    "prove",
    "design",
    "summarize",
    "research",
    "outline",
    "explică",  # Romanian — keeps RO+EN routing symmetric
    "analizează",
    "compară",
)


class RoutingLLMProvider:
    """Local + remote LLM routing per §16.3."""

    name = "routing"
    supports_thinking = True
    supports_tools = True

    def __init__(self) -> None:
        self._local: Optional[LLMProvider] = None
        self._remote: Optional[LLMProvider] = None
        self._local_name: str = "ollama"
        self._remote_name: str = "openai_compat"
        self._think_hard_words: tuple = _DEFAULT_THINK_HARD
        self._think_hard_re: Optional[Pattern[str]] = None
        self._think_hard_chars: int = 200
        self._long_context_messages: int = 12
        # The most recent inner provider that handled a call. Used by
        # the ``last_confidence`` property below to forward the
        # provider's confidence snapshot to consumers (reflections
        # gate). Without this, a deployment using ``provider: routing``
        # would see ``last_confidence == None`` permanently because
        # the wrapper never had the attribute itself.
        self._last_used: Optional[LLMProvider] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self._local_name = cfg.get("local") or self._local_name
        self._remote_name = cfg.get("remote") or self._remote_name
        backends: Dict[str, Dict[str, Any]] = cfg.get("backends") or {}

        words = cfg.get("think_hard_words")
        if words:
            self._think_hard_words = tuple(w.lower() for w in words)
        self._think_hard_chars = int(cfg.get("think_hard_chars", self._think_hard_chars))
        self._long_context_messages = int(
            cfg.get("long_context_messages", self._long_context_messages)
        )

        # Compile a word-boundary regex so ``"analyze"`` doesn't match
        # ``"paralyze"``. ``re.UNICODE`` is the str-default in Python 3,
        # which lets ``\b`` work correctly on Romanian inflected forms
        # (``explică``, ``analizează``, etc.) — the regex matches the
        # canonical form; downstream Romanian inflections get under-routed
        # to local rather than over-routed to the paid remote.
        if self._think_hard_words:
            pattern = (
                r"\b(?:"
                + "|".join(re.escape(w) for w in self._think_hard_words)
                + r")\b"
            )
            self._think_hard_re = re.compile(pattern, re.IGNORECASE | re.UNICODE)
        else:
            self._think_hard_re = None

        local_cfg = backends.get(self._local_name) or {}
        remote_cfg = backends.get(self._remote_name) or {}
        # Construct both eagerly. The remote provider tolerates a missing
        # API key (it warns at setup) so the routing fallback path stays
        # available end-to-end.
        self._local = await load_provider("llm", self._local_name, local_cfg)
        self._remote = await load_provider("llm", self._remote_name, remote_cfg)

        LOGGER.info(
            "🔀 RoutingLLM ready (local=%s, remote=%s, think_hard_chars=%d)",
            self._local_name,
            self._remote_name,
            self._think_hard_chars,
        )

    async def teardown(self) -> None:
        for backend in (self._remote, self._local):
            if backend is None:
                continue
            try:
                await backend.teardown()
            except Exception:  # pragma: no cover - shutdown best-effort
                LOGGER.debug("teardown failed for routed backend", exc_info=True)
        self._local = None
        self._remote = None

    # --- Routing ---------------------------------------------------------

    def _pick(self, messages: List[Message]) -> tuple[LLMProvider, LLMProvider]:
        """Return ``(primary, fallback)``. Fallback is always local."""

        if self._local is None or self._remote is None:
            raise RuntimeError("RoutingLLMProvider.setup() was not awaited")

        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        long_message = len(last_user) > self._think_hard_chars
        long_history = len(messages) > self._long_context_messages
        think_hard = bool(
            self._think_hard_re and self._think_hard_re.search(last_user)
        )

        if think_hard or long_message or long_history:
            return self._remote, self._local
        return self._local, self._local  # primary = fallback in the local path

    # --- Completions -----------------------------------------------------

    @property
    def last_confidence(self) -> Optional[Dict[str, Any]]:
        """Forward the inner provider's confidence snapshot.

        Returns ``None`` when no provider has handled a call yet, or
        when the inner provider doesn't track confidence (e.g. a
        ``null`` LLM). Without this property, a deployment using
        ``provider: routing`` would see ``last_confidence == None``
        permanently because the wrapper itself doesn't compute it.
        """

        if self._last_used is None:
            return None
        return getattr(self._last_used, "last_confidence", None)

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
    ) -> Completion:
        primary, fallback = self._pick(messages)
        try:
            self._last_used = primary
            return await primary.complete(messages, tools)
        except Exception as exc:
            if primary is fallback:
                raise
            LOGGER.warning(
                "primary LLM (%s) failed (%s); falling back to %s",
                primary.name,
                exc,
                fallback.name,
            )
            self._last_used = fallback
            return await fallback.complete(messages, tools)

    def stream(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
    ) -> AsyncIterator[Token]:
        return self._stream_impl(messages, tools)

    async def _stream_impl(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
    ) -> AsyncIterator[Token]:
        primary, fallback = self._pick(messages)
        self._last_used = primary
        emitted = False
        try:
            async for token in primary.stream(messages, tools):
                emitted = True
                yield token
            return
        except Exception as exc:
            if emitted or primary is fallback:
                # Mid-stream failure can't be recovered without surfacing
                # garbled output. Re-raise so the orchestrator can show a
                # graceful "I lost connection" line.
                raise
            LOGGER.warning(
                "primary LLM (%s) stream failed before any tokens (%s); "
                "falling back to %s",
                primary.name,
                exc,
                fallback.name,
            )

        self._last_used = fallback
        async for token in fallback.stream(messages, tools):
            yield token


register_provider("llm", "routing", RoutingLLMProvider)


_: Optional[LLMProvider] = None  # type: ignore[assignment]


__all__ = ["RoutingLLMProvider"]
