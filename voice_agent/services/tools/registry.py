"""Lightweight tool-handler registry — owned by the agent, not the registry.

The provider-registry in ``voice_agent.registry`` is for swap-out backends
(VAD/STT/TTS/LLM/...). Tools are different: they're called *by* the LLM,
they're owned by the agent process, and there's no concept of "swap to
a different web_search at runtime." So they get their own micro-registry.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Awaitable, Dict, List, Optional

from voice_agent.contracts.tools import ToolHandler
from voice_agent.contracts.types import Tool

LOGGER = logging.getLogger(__name__)


class ToolRegistry:
    """Holds ``ToolHandler``s and dispatches LLM tool calls."""

    def __init__(self) -> None:
        self._handlers: Dict[str, ToolHandler] = {}

    def register(self, handler: ToolHandler) -> None:
        self._handlers[handler.name] = handler

    def schemas(self) -> List[Tool]:
        return [h.schema for h in self._handlers.values()]

    def names(self) -> List[str]:
        return list(self._handlers.keys())

    def begin_turn(self) -> None:
        """Notify each handler that a new user turn has started.

        Handlers with a ``begin_turn`` method (e.g., the web_search
        tool's per-turn budget reset) get called; others are skipped.
        Called by the orchestrator at the top of each user-utterance
        path so per-turn state is bounded.
        """

        for handler in self._handlers.values():
            begin = getattr(handler, "begin_turn", None)
            if callable(begin):
                try:
                    begin()
                except Exception:  # pragma: no cover - defensive
                    LOGGER.debug("tool %s begin_turn failed", handler.name, exc_info=True)

    async def dispatch(self, name: str, arguments: Dict[str, Any]) -> Any:
        handler = self._handlers.get(name)
        if handler is None:
            return {"error": f"unknown tool: {name}"}
        try:
            result = await handler.call(arguments or {})
        except Exception as exc:
            LOGGER.warning("tool %s call failed: %s", name, exc)
            return {"error": f"{type(exc).__name__}: {exc}"}
        return result

    async def teardown(self) -> None:
        for handler in self._handlers.values():
            close = getattr(handler, "teardown", None)
            if callable(close):
                try:
                    await close()
                except Exception:  # pragma: no cover
                    LOGGER.debug("tool teardown failed", exc_info=True)
        self._handlers.clear()


def parse_tool_call_arguments(raw: Any) -> Dict[str, Any]:
    """Best-effort parse of an LLM-supplied tool-call arguments value.

    OpenAI emits ``arguments`` as a JSON-encoded string; some providers
    deliver a dict directly. This helper normalises both shapes.
    """

    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


__all__ = ["ToolRegistry", "parse_tool_call_arguments"]
