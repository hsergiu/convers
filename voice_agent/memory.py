"""Conversation memory helpers for the hybrid voice agent."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass
class Message:
    """Single conversational exchange."""

    role: str
    content: str


class ConversationMemory:
    """Lightweight in-memory store for recent conversation turns.

    The store keeps messages in insertion order and trims older entries so the
    combined character budget stays within ``max_chars``. The simple interface is
    deliberately designed so richer memory backends (vector stores, MCP servers,
    etc.) can slot in later by implementing the same surface area.

    **Thread safety**: ``add_user``, ``add_assistant``, ``add_system`` and the
    snapshot accessors (:attr:`messages`, :meth:`as_chat_messages`,
    :meth:`to_formatted_prompt`) hold an internal lock. With the streaming
    pipeline dispatching to a worker thread, ``add_assistant`` runs on the
    asyncio loop while ``add_user`` runs on the listen loop — without the
    lock a fast user follow-up could land between an assistant's text-build
    and its trim, mixing turn order. The lock is uncontended in the
    common case (one mutator at a time) and adds nothing to per-call cost.
    """

    def __init__(
        self,
        *,
        max_chars: int = 4000,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.max_chars = max_chars if max_chars > 0 else 4000
        self.system_prompt = system_prompt.strip() if system_prompt else ""
        self._messages: List[Message] = []
        self._lock = threading.Lock()
        if self.system_prompt:
            self._messages.append(Message("system", self.system_prompt))

    @property
    def messages(self) -> Iterable[Message]:
        with self._lock:
            return tuple(self._messages)

    def add_user(self, content: str) -> None:
        self._add("user", content)

    def add_assistant(self, content: str) -> None:
        self._add("assistant", content)

    def add_system(self, content: str) -> None:
        self._add("system", content)

    def to_formatted_prompt(self) -> str:
        with self._lock:
            lines = [f"{msg.role.capitalize()}: {msg.content}" for msg in self._messages]
        lines.append("Assistant:")
        return "\n".join(lines)

    def as_chat_messages(self) -> List[Dict[str, str]]:
        with self._lock:
            return [{"role": msg.role, "content": msg.content} for msg in self._messages]

    def _add(self, role: str, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        with self._lock:
            self._messages.append(Message(role, content))
            self._trim_locked()

    def _trim_locked(self) -> None:
        """``_trim`` body, callable while ``_lock`` is held.

        ``max_chars`` bounds the rolling user/assistant buffer ONLY — the
        system prompt at index 0 is fixed at init and exempt from the
        budget. Without this exemption, a system prompt larger than
        ``max_chars`` would push the trim loop to evict every newly-added
        user/assistant message immediately, leaving the LLM with the
        system prompt and nothing else (the user's current message
        included). The §12 "Persona-as-only-context" failure mode.

        **Asymmetry to know about**: only the system message at index 0
        is exempt. Any *additional* system-role message added later (e.g.
        a runtime instruction injection) lives in the rolling buffer and
        IS subject to the trim — same treatment as user/assistant. This
        is intentional: a replayed-from-store system message would
        otherwise accumulate and squeeze the budget the same way the
        original bug did.
        """
        if self.max_chars <= 0:
            return
        # Keep system prompt if present; drop oldest non-system messages first.
        index = 1 if self._messages and self._messages[0].role == "system" else 0
        # Sum only the trimmable (non-system) messages — the system prompt
        # is fixed at init and not counted against the rolling budget.
        total_chars = sum(len(msg.content) for msg in self._messages[index:])
        while total_chars > self.max_chars and len(self._messages) > index:
            removed = self._messages.pop(index)
            total_chars -= len(removed.content)


__all__ = ["ConversationMemory", "Message"]
