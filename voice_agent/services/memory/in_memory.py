"""In-process MemoryStore — wraps the existing ``ConversationMemory``.

The Phase-1 default. Char-budgeted, non-persistent, no semantic search.
Drop-in replacement for the current behaviour so the agent keeps working
without on-disk state.

Caveat (per §3.5 of the plan): ``recent(budget_tokens)`` is interpreted as
an *approximate character budget* here — the wrapped ``ConversationMemory``
counts characters, not tokens. The persistent ``sqlite`` provider follows
the same convention so the contract surface stays consistent.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from voice_agent.contracts.memory import MemoryStore
from voice_agent.contracts.types import ConversationEvent, Message
from voice_agent.memory import ConversationMemory
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class InMemoryStore:
    """``MemoryStore`` backed by ``ConversationMemory``."""

    name = "in_memory"

    def __init__(self) -> None:
        self._memory: Optional[ConversationMemory] = None
        self._lock = asyncio.Lock()

    async def setup(self, cfg: Dict[str, Any]) -> None:
        max_chars = int(cfg.get("max_chars", 4000))
        system_prompt = cfg.get("system_prompt") or None
        self._memory = ConversationMemory(max_chars=max_chars, system_prompt=system_prompt)
        LOGGER.info("🧠 InMemoryStore ready (max_chars=%d)", max_chars)

    async def teardown(self) -> None:
        self._memory = None

    async def append(self, evt: ConversationEvent) -> None:
        if self._memory is None:
            raise RuntimeError("InMemoryStore.setup() was not awaited")
        role = evt.payload.get("role") or evt.kind
        text = evt.payload.get("text") or ""
        if not text or role not in ("user", "assistant", "system"):
            return
        async with self._lock:
            if role == "user":
                self._memory.add_user(text)
            elif role == "assistant":
                self._memory.add_assistant(text)
            else:
                self._memory.add_system(text)

    async def recent(self, budget_tokens: int) -> List[Message]:
        if self._memory is None:
            raise RuntimeError("InMemoryStore.setup() was not awaited")
        async with self._lock:
            messages = list(self._memory.messages)
        # Treat the budget as approximate-characters per §3.5 caveat.
        return _trim_to_budget(messages, budget_chars=budget_tokens)

    async def search(self, query: str, k: int = 8) -> List[Message]:
        # In-memory has no index; substring scan is the most useful fallback
        # for v1 — better than returning [] so the contract stays meaningful
        # for unit tests and for agents that haven't enabled SQLite.
        if not query or self._memory is None:
            return []
        needle = query.lower()
        async with self._lock:
            hits = [m for m in self._memory.messages if needle in m.content.lower()]
        return [Message(role=m.role, content=m.content) for m in hits[-k:]]

    async def snapshot(self) -> Dict[str, Any]:
        if self._memory is None:
            return {"provider": self.name, "messages": []}
        async with self._lock:
            messages = [
                {"role": m.role, "content": m.content} for m in self._memory.messages
            ]
        return {"provider": self.name, "messages": messages}


def _trim_to_budget(messages: List[Any], budget_chars: int) -> List[Message]:
    out: List[Message] = []
    used = 0
    for m in reversed(messages):
        cost = len(m.content)
        if out and used + cost > budget_chars:
            break
        out.append(Message(role=m.role, content=m.content))
        used += cost
    out.reverse()
    return out


register_provider("memory", "in_memory", InMemoryStore)


_: Optional[MemoryStore] = None  # type: ignore[assignment]


__all__ = ["InMemoryStore"]
