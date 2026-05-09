"""Ollama LLM provider.

Replaces the Rust ``FastHttpClient`` path (per §6 of the plan) with an
``httpx.AsyncClient`` that reuses connections across calls. Streaming
honours Ollama's NDJSON streaming protocol; non-streaming uses the simple
``/api/generate`` JSON response.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from voice_agent.contracts.llm import LLMProvider
from voice_agent.contracts.types import Completion, Message, Token, Tool
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)

DEFAULT_PRIORITY = (
    "llama3:8b",
    "llama3:8b-instruct",
    "llama3.1:8b-instruct",
)


class OllamaLLMProvider:
    """``LLMProvider`` backed by a local (or LAN) Ollama daemon.

    Honours a ``priority_models`` list — the provider walks the list and uses
    the first model that returns a non-empty response. This preserves the
    fallback semantics of the previous ``ModelManager.query_with_rust``.
    """

    name = "ollama"
    supports_thinking = False
    supports_tools = False  # Ollama tool-calling lands in Phase 7.

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None
        self._url: str = "http://localhost:11434/api/generate"
        self._priority: List[str] = list(DEFAULT_PRIORITY)
        self._timeout: float = 30.0
        self._headers: Dict[str, str] = {}
        self._payload_template: Dict[str, Any] = {
            "stream": False,
            # Ollama's /api/generate uses ``num_predict`` (not ``max_tokens``)
            # to cap output length. The OpenAI-style key is silently ignored.
            "options": {"temperature": 0.7, "num_predict": 150},
        }

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self._url = cfg.get("request_url") or self._url
        self._timeout = float(cfg.get("timeout", self._timeout))
        self._headers = dict(cfg.get("headers") or {})
        priority = cfg.get("priority_models") or []
        if priority:
            self._priority = [name for name in priority if name]

        payload_override = cfg.get("request_payload") or {}
        merged = deepcopy(self._payload_template)
        merged.update({k: v for k, v in payload_override.items() if k != "model"})
        self._payload_template = merged

        # Single client reused across calls — connection pooling matters at
        # voice-agent latencies (saves ~10–30 ms per request on warm sockets).
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers=self._headers or None,
        )
        LOGGER.info(
            "🦙 Ollama LLM ready (url=%s, models=%s)",
            self._url,
            ",".join(self._priority),
        )

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
        *,
        max_tokens: Optional[int] = None,
    ) -> Completion:
        if self._client is None:
            raise RuntimeError("OllamaLLMProvider.setup() was not awaited")
        if tools:
            LOGGER.debug("Ollama tools=%s ignored — Phase 7 work", [t.name for t in tools])

        prompt = _format_prompt(messages)
        last_error: Optional[str] = None

        for model in self._priority:
            payload = self._build_payload(
                model, prompt, messages, stream=False, max_tokens=max_tokens
            )
            try:
                response = await self._client.post(self._url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{model}: {exc!s}"
                LOGGER.debug("Ollama model %s transport error: %s", model, exc)
                continue

            if response.status_code != 200:
                last_error = f"{model}: HTTP {response.status_code}"
                LOGGER.debug("Ollama model %s returned %s", model, response.status_code)
                continue

            data = response.json()
            text = _extract_text(data).strip()
            if not text:
                last_error = f"{model}: empty response"
                continue
            return Completion(text=text, finish_reason=data.get("done_reason", "stop"))

        return Completion(
            text=f"Sorry, I'm having connection issues. ({last_error or 'no model responded'})",
            finish_reason="error",
        )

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
        if self._client is None:
            raise RuntimeError("OllamaLLMProvider.setup() was not awaited")
        if tools:
            LOGGER.debug("Ollama tools=%s ignored — Phase 7 work", [t.name for t in tools])

        prompt = _format_prompt(messages)
        for model in self._priority:
            payload = self._build_payload(model, prompt, messages, stream=True)
            try:
                async with self._client.stream("POST", self._url, json=payload) as response:
                    if response.status_code != 200:
                        LOGGER.debug(
                            "Ollama stream model %s returned %s", model, response.status_code
                        )
                        continue
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        chunk = _extract_text(data)
                        if chunk:
                            yield Token(text=chunk)
                        if data.get("done"):
                            return
                return
            except httpx.HTTPError as exc:
                LOGGER.debug("Ollama stream model %s transport error: %s", model, exc)
                continue

    def _build_payload(
        self,
        model: str,
        prompt: str,
        messages: List[Message],
        *,
        stream: bool,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        # ``/api/generate`` consumes ``prompt`` (string); ``/api/chat`` consumes
        # ``messages`` (list of role/content). The previous build sent both to
        # ``/api/generate`` so the latter was discarded silently. Pick the
        # right field based on the configured endpoint to avoid that waste.
        payload = deepcopy(self._payload_template)
        payload["model"] = model
        payload["stream"] = stream
        if self._url.rstrip("/").endswith("/api/chat"):
            payload["messages"] = [{"role": m.role, "content": m.content} for m in messages]
        else:
            payload["prompt"] = prompt
        # Per-call output cap. Ollama uses ``num_predict`` (NOT ``max_tokens``,
        # which is silently ignored — see §12 of AGENT_INTERNALS.md). The
        # global default lives in the template; reflection handlers
        # (relationship_memo, agent_beliefs, etc.) override here so their
        # JSON outputs aren't truncated mid-string at the 150-token voice
        # cap. Voice path leaves ``max_tokens=None`` and inherits the
        # template's tighter limit.
        if max_tokens is not None:
            opts = dict(payload.get("options") or {})
            opts["num_predict"] = int(max_tokens)
            payload["options"] = opts
        return payload

    async def prewarm_for_reflections(self) -> None:
        """Trigger an Ollama model reload at full GPU residency.

        The agent calls this at session-end after tearing down XTTS+Whisper.
        Live conversation runs the LLM with a deliberate ``num_gpu`` cap
        (see ``config/models.json``) so transient STT/TTS workspace
        allocations don't OOM. Once those models are gone, the LLM can
        consume the freed VRAM — but Ollama's allocator doesn't rebalance
        a loaded model. We force a reload by sending a tiny generate
        request with ``num_gpu: -1`` (all layers on GPU). The next
        reflection call inherits that layer split. Cost: ~7s of cold
        reload, paid once per session-end. Win: 5 reflection handlers
        each run ~2-3× faster.
        """

        if self._client is None:
            return
        for model in self._priority:
            payload = {
                "model": model,
                "prompt": "ok",
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_gpu": -1, "num_predict": 1},
            }
            try:
                # Explicit per-call timeout (overrides the client-level
                # default which can be as high as 30s). The agent caps
                # the whole prewarm pass at 15s via asyncio.wait_for;
                # this matches that ceiling so a stalled httpx POST is
                # cancelled at the same time the outer wait_for fires,
                # rather than orphaning the request on the loop.
                response = await self._client.post(
                    self._url, json=payload, timeout=15.0
                )
            except httpx.HTTPError as exc:
                LOGGER.debug("Ollama prewarm transport error on %s: %s", model, exc)
                continue
            if response.status_code == 200:
                LOGGER.info("🔥 LLM prewarmed for reflections (model=%s, num_gpu=-1)", model)
                return
            LOGGER.debug(
                "Ollama prewarm returned %s on %s; trying next priority",
                response.status_code, model,
            )

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _format_prompt(messages: List[Message]) -> str:
    lines = [f"{m.role.capitalize()}: {m.content}" for m in messages]
    lines.append("Assistant:")
    return "\n".join(lines)


def _extract_text(data: Dict[str, Any]) -> str:
    """Pull text from either ``/api/generate`` or ``/api/chat`` payloads."""

    if "response" in data:
        return data.get("response") or ""
    message = data.get("message")
    if isinstance(message, dict):
        return message.get("content") or ""
    return ""


register_provider("llm", "ollama", OllamaLLMProvider)


_: Optional[LLMProvider] = None  # type: ignore[assignment]


__all__ = ["OllamaLLMProvider"]
