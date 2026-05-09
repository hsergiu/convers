"""LLM provider for a local llama.cpp ``llama-server`` (C++).

Thin specialization of :class:`OpenAICompatLLMProvider` — same wire protocol
(``POST /v1/chat/completions``, OpenAI SSE streaming, OpenAI tool-call
deltas), so all the parsing, ``<think>`` stripping, and tool-call accumulator
logic is reused. This subclass exists for three reasons:

1. Carry sensible defaults for a local server (``http://127.0.0.1:8080/v1``,
   no API key required) so a config that omits ``base_url``/``model`` still
   works out of the box.
2. Suppress the missing-API-key WARNING from the parent — ``llama-server``
   does not enforce ``Authorization``, but the parent's startup log assumes
   any missing key is an error.
3. Implement :meth:`prewarm_for_reflections` — the agent's session-end hook —
   by sending a single-token completion to keep the OS from paging expert
   tensors out before the reflection burst runs. Unlike Ollama, llama.cpp
   has no ``num_gpu`` runtime knob to rebalance: residency is fixed at load
   time by ``--n-cpu-moe``.

Used as the convers default LLM provider per the MoE migration; see
``project_moe_migration`` memory and ``AGENT_INTERNALS.md``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from voice_agent.contracts.llm import LLMProvider
from voice_agent.registry import register_provider
from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

LOGGER = logging.getLogger(__name__)


class LlamaCppOpenAIProvider(OpenAICompatLLMProvider):
    """OpenAI-compatible client wired for a local llama.cpp ``llama-server``."""

    name = "llamacpp_openai"
    # ``--jinja`` is now passed by ``scripts/start_llm_server.sh``, which
    # makes llama-server render Qwen3's GGUF-embedded chat template
    # (tool-call definitions + tool-result parsing). Single-tool dispatch
    # (web_search alone, or graph_query alone per round) works.
    #
    # **Multi-tool caveat (still open):** llama-server's OpenAI tool-call
    # deltas can drop ``index`` across multi-tool streams; that breaks
    # ``OpenAICompatLLMProvider``'s accumulator (keyed on int(index, 0) —
    # different tool calls would silently merge into slot 0). The agent's
    # current dispatch loop only fires one tool per LLM round (each round
    # restarts the stream after the previous tool resolves), so this is
    # not exercised today. If a future model+template combo emits
    # multiple parallel tool calls in one round, revisit the accumulator
    # at ``OpenAICompatLLMProvider._aggregate_tool_calls``.
    supports_tools = True

    def __init__(self) -> None:
        super().__init__()
        self._base_url = "http://127.0.0.1:8080/v1"
        self._model = "qwen3-30b-a3b-instruct-2507"

    async def setup(self, cfg: Dict[str, Any]) -> None:
        cfg = dict(cfg)
        if not cfg.get("api_key") and not cfg.get("api_key_env"):
            cfg["api_key"] = "no-auth"
        await super().setup(cfg)
        LOGGER.info(
            "🦙 llamacpp_openai ready (base=%s, model=%s)",
            self._base_url,
            self._model,
        )

    async def prewarm_for_reflections(self) -> None:
        """Send a single-token completion to keep the session warm.

        Unlike the Ollama provider, this does NOT trigger a reload at full
        GPU residency — llama.cpp fixes the layer split at load time via
        ``--n-cpu-moe`` (see project_moe_migration memory). The only thing
        this prewarm buys is a hot KV/SSE path: a recent connection so the
        first reflection ``complete()`` doesn't pay the ~30-50 ms TCP +
        TLS-equivalent setup or hit a stale-keepalive socket. If the OS
        page-cached expert tensors get evicted between session-end and
        the reflection burst, this won't fix that — restart the server.
        """

        if self._client is None:
            return
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 1,
            "stream": False,
        }
        try:
            response = await self._client.post(url, json=payload, timeout=15.0)
        except httpx.HTTPError as exc:
            LOGGER.debug("llamacpp_openai prewarm transport error: %s", exc)
            return
        if response.status_code == 200:
            LOGGER.info("🔥 llama-server prewarmed for reflections")
        else:
            # Non-200 here is operationally significant (server up but
            # rejecting requests — wrong model loaded, OOM at load,
            # routing misconfigured). Log at WARNING so the operator
            # gets a breadcrumb instead of silently slow reflections.
            LOGGER.warning(
                "llamacpp_openai prewarm returned HTTP %s; reflections may "
                "fail or run cold (check %s server log)",
                response.status_code,
                self._base_url,
            )


register_provider("llm", "llamacpp_openai", LlamaCppOpenAIProvider)


_: Optional[LLMProvider] = None  # type: ignore[assignment]


__all__ = ["LlamaCppOpenAIProvider"]
