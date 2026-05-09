"""LLM provider contract — see `MODULARIZATION_PLAN.md` §3.4 and §16.3."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable

from voice_agent.contracts.types import Completion, Message, Token, Tool


@runtime_checkable
class LLMProvider(Protocol):
    """Language model.

    Implementations may be local (Ollama, llama.cpp, vLLM, …) or remote
    (DeepSeek, Groq, OpenAI, Anthropic, Gemini, …). The contract is
    deliberately small — tool calling, thinking-mode parsing, and the
    routing/fallback logic from §16.3 live above this layer in the
    orchestrator and in a wrapping ``RoutingLLMProvider``.
    """

    name: str
    supports_thinking: bool
    supports_tools: bool

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
        *,
        max_tokens: Optional[int] = None,
    ) -> Completion: ...

    def stream(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
    ) -> AsyncIterator[Token]: ...

    async def prewarm_for_reflections(self) -> None:
        """Optional hook the agent calls at session-end *before* running
        the reflection handler burst (journal / profile / beliefs / memo /
        consolidation), once TTS+STT have been torn down to free VRAM.

        Implementations may use this to reconfigure for max throughput on
        the freed GPU — e.g. Ollama can trigger a model reload with
        ``num_gpu=-1`` (all layers on GPU) so the reflection loop doesn't
        pay the partial-offload prefill cost. Default is a no-op for
        providers where there's nothing to do (cloud APIs, providers
        without a layer-residency knob).
        """
        return None

    async def teardown(self) -> None: ...


__all__ = ["LLMProvider"]
