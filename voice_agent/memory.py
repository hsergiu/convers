"""Conversation memory helpers for the hybrid voice agent."""

from __future__ import annotations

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
        if self.system_prompt:
            self._messages.append(Message("system", self.system_prompt))

    @property
    def messages(self) -> Iterable[Message]:
        return tuple(self._messages)

    def add_user(self, content: str) -> None:
        self._add("user", content)

    def add_assistant(self, content: str) -> None:
        self._add("assistant", content)

    def add_system(self, content: str) -> None:
        self._add("system", content)

    def to_formatted_prompt(self) -> str:
        lines = [f"{msg.role.capitalize()}: {msg.content}" for msg in self._messages]
        lines.append("Assistant:")
        return "\n".join(lines)

    def as_chat_messages(self) -> List[Dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in self._messages]

    def _add(self, role: str, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        self._messages.append(Message(role, content))
        self._trim()

    def _trim(self) -> None:
        if self.max_chars <= 0:
            return
        total_chars = sum(len(msg.content) for msg in self._messages)
        # Keep system prompt if present; drop oldest non-system messages first.
        index = 1 if self._messages and self._messages[0].role == "system" else 0
        while total_chars > self.max_chars and len(self._messages) > index:
            removed = self._messages.pop(index)
            total_chars -= len(removed.content)


__all__ = ["ConversationMemory", "Message"]
