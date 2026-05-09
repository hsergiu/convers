"""Tool contract — see `MODULARIZATION_PLAN.md` §3.4 / §16.9 Phase 7.

A ``Tool`` instance describes the function the LLM may call (already in
`contracts/types.py`); a ``ToolHandler`` actually executes the call. The
agent owns a registry of handlers keyed by tool name and dispatches on
each tool-call emitted by the LLM.

Keeping the registry tiny is deliberate — tool calling is a 1-day win on
top of the existing LLM stream and we don't want to recreate LangChain.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Protocol, runtime_checkable

from voice_agent.contracts.types import Tool


@runtime_checkable
class ToolHandler(Protocol):
    """Executes a single tool. Return value is JSON-serializable."""

    name: str
    schema: Tool

    async def call(self, arguments: Dict[str, Any]) -> Any: ...


__all__ = ["ToolHandler"]
