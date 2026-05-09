"""OpenAI-compatible LLM provider.

One adapter covers the long tail of "/v1/chat/completions" services per
`MODULARIZATION_PLAN.md` §3.4 — DeepSeek, Groq, OpenRouter, Together,
Fireworks, OpenAI itself, and any local server that mimics the API
(vLLM, llama.cpp, tabbyAPI, LM Studio).

Streaming uses the OpenAI SSE format (``data: {...}`` lines, terminated by
``data: [DONE]``). Non-streaming uses the standard JSON response. API key
is read from ``cfg["api_key"]`` first, then ``cfg["api_key_env"]`` (an
env-var name). Missing keys log a warning at setup but do not fail —
many local OpenAI-compatible servers don't require auth, and the
``RoutingLLMProvider`` (§16.3) wants to construct this provider eagerly
even when the key is absent so it can fall back to local cleanly.
"""

from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from voice_agent import events as events_bus
from voice_agent.contracts.llm import LLMProvider
from voice_agent.contracts.types import Completion, Message, Token, Tool, ToolCall
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


# Common DeepSeek thinking-mode delimiters; emitted by ``deepseek-reasoner``
# and re-used by other reasoning models. Kept as constants so the
# orchestrator can strip them from spoken responses while persisting them
# for context (§3.4).
THINKING_OPEN = "<think>"
THINKING_CLOSE = "</think>"


class OpenAICompatLLMProvider:
    """``LLMProvider`` for any OpenAI-compatible /v1/chat/completions API."""

    name = "openai_compat"
    supports_thinking = True
    supports_tools = True

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None
        self._base_url: str = "https://api.openai.com/v1"
        self._model: str = "gpt-4o-mini"
        self._timeout: float = 30.0
        self._headers: Dict[str, str] = {}
        self._extra_payload: Dict[str, Any] = {}
        self._has_key: bool = False
        # Aggregated logprob signal from the most recent completion or
        # streaming call. ``None`` when the request didn't enable
        # ``logprobs`` or the server didn't return per-token logprobs.
        # Consumers (reflections layer) read this to gate write decisions
        # on confidence — see ``reflections.py:_run_reflection``.
        self.last_confidence: Optional[Dict[str, Any]] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        # Accept the legacy ``LLMConfig`` schema (``request_url`` /
        # ``request_payload.model``) as fallbacks for ``base_url`` / ``model``
        # so a deployment that flips ``llm.provider`` from ``ollama`` to
        # ``openai_compat`` doesn't have to rewrite its config file.
        self._base_url = (
            cfg.get("base_url") or cfg.get("request_url") or self._base_url
        ).rstrip("/")
        request_payload = cfg.get("request_payload") or {}
        self._model = (
            cfg.get("model")
            or (request_payload.get("model") if isinstance(request_payload, dict) else None)
            or self._model
        )
        self._timeout = float(cfg.get("timeout", self._timeout))
        self._extra_payload = deepcopy(cfg.get("extra_payload") or {})

        api_key = cfg.get("api_key")
        if not api_key:
            env_name = cfg.get("api_key_env") or "OPENAI_API_KEY"
            api_key = os.getenv(env_name)
        self._has_key = bool(api_key)

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # Allow callers to pass through provider-specific headers (e.g.
        # OpenRouter's ``HTTP-Referer`` / ``X-Title``).
        for key, value in (cfg.get("headers") or {}).items():
            headers[str(key)] = str(value)
        self._headers = headers

        self._client = httpx.AsyncClient(timeout=self._timeout, headers=headers)
        if not self._has_key:
            LOGGER.warning(
                "openai_compat LLM has no API key (base=%s, model=%s) — calls will fail "
                "until one is set; routing fallback should pick this up",
                self._base_url,
                self._model,
            )
        else:
            LOGGER.info(
                "🌐 openai_compat LLM ready (base=%s, model=%s)",
                self._base_url,
                self._model,
            )

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # --- Completions -----------------------------------------------------

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]] = None,
        *,
        max_tokens: Optional[int] = None,
    ) -> Completion:
        if self._client is None:
            raise RuntimeError("OpenAICompatLLMProvider.setup() was not awaited")

        payload = self._build_payload(messages, tools, stream=False, max_tokens=max_tokens)
        url = f"{self._base_url}/chat/completions"
        try:
            response = await self._client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"openai_compat transport error: {exc}") from exc

        if response.status_code != 200:
            body = response.text[:300]
            raise RuntimeError(
                f"openai_compat HTTP {response.status_code} from {url}: {body}"
            )

        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text, thinking = _split_thinking(message.get("content") or "")

        tool_calls: List[ToolCall] = []
        for raw in (message.get("tool_calls") or []):
            parsed = _parse_tool_call(raw)
            if parsed is not None:
                tool_calls.append(parsed)

        # Capture logprob-derived confidence on the same provider
        # attribute the streaming path uses, so reflection-layer
        # consumers can read ``self.llm.last_confidence`` after either
        # call shape and not care which one ran.
        self._update_last_confidence(_extract_logprobs_from_choice(choice))

        return Completion(
            text=text.strip(),
            thinking=thinking,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
        )

    def _update_last_confidence(self, token_logprobs: List[float]) -> None:
        """Store an aggregated confidence summary for downstream consumers.

        Sets ``self.last_confidence`` to ``None`` when no logprobs were
        returned (request didn't enable logprobs, or server didn't
        produce them) — consumers must handle the ``None`` case
        explicitly rather than receive a stale value from a prior call.
        """

        if not token_logprobs:
            self.last_confidence = None
            return
        import math

        n = len(token_logprobs)
        geo = math.exp(sum(token_logprobs) / n)
        mn = math.exp(min(token_logprobs))
        self.last_confidence = {
            "geo_mean_prob": round(geo, 4),
            "min_prob": round(mn, 4),
            "n_tokens": n,
        }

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
            raise RuntimeError("OpenAICompatLLMProvider.setup() was not awaited")

        payload = self._build_payload(messages, tools, stream=True)
        # Streaming = live conversation. Ask llama-server to reuse its
        # cached KV prefix for our persona system prompt across turns —
        # the matching ``--cache-reuse 256 --keep -1`` flags on the
        # server side make that ~80–180 ms TFFT cheaper. ``setdefault``
        # so a user override in ``extra_payload`` (e.g. ``false`` for
        # debugging) wins. CRITICAL: not added to ``complete()`` (the
        # reflection path) — different system prompts there would
        # evict the conversation cache otherwise.
        payload.setdefault("cache_prompt", True)
        url = f"{self._base_url}/chat/completions"
        in_thinking = False
        # Carryover holds trailing characters that *might* be the start of
        # the next ``<think>`` / ``</think>`` tag — straddling SSE deltas.
        # Without this, a tag split across chunks corrupts the spoken
        # stream by emitting the partial tag prefix as user-facing text.
        carry = ""
        # Tool-call accumulator. OpenAI splits one tool call across many
        # SSE deltas: the first chunk has ``id`` + function ``name`` +
        # the opening of ``arguments``; subsequent chunks append more
        # ``arguments`` JSON until ``finish_reason: tool_calls`` arrives.
        # We accumulate keyed by the delta's ``index`` (multiple parallel
        # tool calls are permitted in one response).
        tool_acc: Dict[int, Dict[str, Any]] = {}
        # Last non-null ``finish_reason`` seen on the stream — typically
        # appears on the final delta. ``"length"`` means we hit the
        # output-token cap (``max_tokens``) and the reply was truncated
        # mid-thought; we surface it loudly so the operator can correlate
        # mid-sentence cutoffs ("So if you're …") with cap-hits instead
        # of guessing.
        final_finish_reason: Optional[str] = None
        # Per-token natural-log probabilities. Populated only when the
        # request asked for ``logprobs: true`` AND the server returned
        # them. Used to compute a side-channel ``llm.confidence`` event
        # (geometric-mean-of-probabilities + min-probability) after the
        # stream ends. Skipped silently if logprobs are absent — the
        # signal is opt-in; downstream consumers handle missing values.
        token_logprobs: List[float] = []

        async with self._client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                body = await response.aread()
                raise RuntimeError(
                    f"openai_compat HTTP {response.status_code} (stream) from {url}: "
                    f"{body[:300]!r}"
                )

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[len("data:") :].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue

                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}

                fr = choice.get("finish_reason")
                if fr:
                    final_finish_reason = fr

                # Logprobs (per-token, optional). Dedup'd into a module
                # helper that tolerates the three observed shapes
                # (logprobs.content / logprobs.tokens / bare list).
                token_logprobs.extend(_extract_logprobs_from_choice(choice))

                content = delta.get("content") or ""
                if content:
                    buffered = carry + content
                    safe_len = _safe_emit_len(buffered, in_thinking)
                    emit, carry = buffered[:safe_len], buffered[safe_len:]
                    for token_text, was_thinking, in_thinking in _split_thinking_stream(
                        emit, in_thinking
                    ):
                        if not token_text:
                            continue
                        yield Token(text=token_text, is_thinking=was_thinking)

                # Tool-call deltas: accumulate per-index slot, keep the
                # ``arguments`` JSON as a string until end-of-stream so we
                # can parse it once with json.loads (partial JSON parse
                # would risk yielding broken Token mid-stream).
                for call_delta in (delta.get("tool_calls") or []):
                    if not isinstance(call_delta, dict):
                        continue
                    index = int(call_delta.get("index", 0))
                    slot = tool_acc.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    if call_delta.get("id"):
                        slot["id"] = call_delta["id"]
                    fn = call_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if "arguments" in fn:
                        slot["arguments"] += fn.get("arguments") or ""

        # Flush any remaining text carry — at end-of-stream there's no
        # more context that could complete a partial think tag.
        if carry:
            for token_text, was_thinking, in_thinking in _split_thinking_stream(
                carry, in_thinking
            ):
                if token_text:
                    yield Token(text=token_text, is_thinking=was_thinking)

        # Surface ``finish_reason: "length"`` as a WARNING + event_bus
        # signal. Without this, hitting ``max_tokens`` is invisible —
        # the stream just stops and the user hears a mid-sentence
        # cutoff with no log to correlate against. The event lands in
        # ``voice_agent_data/events/session-*.jsonl`` for after-the-
        # fact analysis (count cap-hits over a session, etc.).
        if final_finish_reason == "length":
            LOGGER.warning(
                "🛟 LLM truncated reply at max_tokens — increase the "
                "cap, tighten the persona for shorter replies, or add "
                "a stop sequence (e.g. '\\n\\n')"
            )
            try:
                events_bus.emit("server", "llm.length_truncated")
            except Exception:  # pragma: no cover — bus must never break LLM
                pass

        # Confidence side-channel. Aggregates per-token natural-log
        # probabilities into two numbers and emits them as a structured
        # event for downstream consumers (reflection layer biases against
        # low-confidence turns, etc.). NEVER reaches TTS — that was the
        # whole point of routing it as a side channel rather than as an
        # in-band ``[c=0.7]`` token (the markdown stripper passes
        # brackets through and TTS would phonetically render them).
        # ``geo_mean_prob`` = average certainty across the whole reply.
        # ``min_prob`` = "weakest link" — flags whether ANY token was
        # uncertain. Different consumers may want different aggregations.
        # Populate ``self.last_confidence`` (consumer-facing snapshot)
        # AND emit ``llm.confidence`` (operator-facing event log).
        # ``_update_last_confidence`` handles the empty case by setting
        # ``last_confidence = None`` so a subsequent call without
        # logprobs doesn't expose stale data.
        self._update_last_confidence(token_logprobs)
        if self.last_confidence is not None:
            try:
                events_bus.emit(
                    "server",
                    "llm.confidence",
                    **self.last_confidence,
                )
            except Exception:  # pragma: no cover — bus must never break LLM
                pass

        # Emit the assembled tool calls as one final Token. The agent's
        # dispatch loop intercepts ``is_tool_call=True`` Tokens, runs
        # each call through the ToolRegistry, appends a tool-role
        # message, and restarts the stream from the augmented messages.
        if tool_acc:
            calls: List[ToolCall] = []
            for index in sorted(tool_acc):
                slot = tool_acc[index]
                if not slot.get("name"):
                    continue
                args_raw = slot.get("arguments") or ""
                try:
                    args = json.loads(args_raw) if args_raw.strip() else {}
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}
                calls.append(
                    ToolCall(
                        id=str(slot.get("id") or ""),
                        name=slot["name"],
                        arguments=args,
                    )
                )
            if calls:
                yield Token(text="", is_tool_call=True, tool_calls=calls)

    # --- Helpers ---------------------------------------------------------

    def _build_payload(
        self,
        messages: List[Message],
        tools: Optional[List[Tool]],
        *,
        stream: bool,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
        }
        payload.update(self._extra_payload)
        # Per-call output cap. Reflection handlers pass a higher value
        # than the global default so JSON outputs aren't truncated
        # mid-string at the voice-reply cap.
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters or {"type": "object", "properties": {}},
                    },
                }
                for t in tools
            ]
        return payload


def _extract_logprobs_from_choice(choice: Dict[str, Any]) -> List[float]:
    """Pull per-token natural-log probabilities out of an OpenAI-shape choice.

    Tolerates three shapes seen in the wild:
    - ``choice.logprobs.content[i].logprob`` — OpenAI / llama-server canonical
    - ``choice.logprobs.tokens[i].logprob`` — some openai-compat shims
    - bare list ``choice.logprobs[i].logprob`` — older shims

    Skips any malformed entries silently rather than raising; the
    confidence signal is opt-in observability and must never break the
    LLM call.
    """

    lp_obj = choice.get("logprobs")
    if isinstance(lp_obj, dict):
        items = lp_obj.get("content") or lp_obj.get("tokens") or []
    elif isinstance(lp_obj, list):
        items = lp_obj
    else:
        return []
    out: List[float] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        lp = item.get("logprob")
        if lp is None:
            continue
        try:
            out.append(float(lp))
        except (TypeError, ValueError):
            continue
    return out


def _split_thinking(text: str) -> tuple[str, Optional[str]]:
    """Strip ``<think>…</think>`` from ``text`` (single block, common case).

    Returns ``(spoken_text, thinking_text or None)``. Models that emit
    multiple thinking blocks — rare today — get all of them concatenated
    into the second tuple field.
    """

    if THINKING_OPEN not in text:
        return text, None

    parts: List[str] = []
    thinking_parts: List[str] = []
    cursor = 0
    while True:
        open_idx = text.find(THINKING_OPEN, cursor)
        if open_idx < 0:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:open_idx])
        close_idx = text.find(THINKING_CLOSE, open_idx + len(THINKING_OPEN))
        if close_idx < 0:
            # Unterminated — treat the rest as thinking
            thinking_parts.append(text[open_idx + len(THINKING_OPEN) :])
            break
        thinking_parts.append(
            text[open_idx + len(THINKING_OPEN) : close_idx]
        )
        cursor = close_idx + len(THINKING_CLOSE)

    return "".join(parts), ("".join(thinking_parts) or None)


def _parse_tool_call(raw: Dict[str, Any]) -> Optional[ToolCall]:
    """Translate one OpenAI ``tool_calls[i]`` dict into a :class:`ToolCall`.

    OpenAI emits ``arguments`` as a JSON-encoded *string*; some
    OpenAI-compat backends pass through a structured dict. We accept
    either and return the parsed-dict form so the agent's dispatcher
    doesn't have to repeat this step per provider.
    """

    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") or {}
    name = (fn.get("name") or "").strip()
    if not name:
        return None
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
            args = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            args = {}
    else:
        args = {}
    return ToolCall(id=str(raw.get("id") or ""), name=name, arguments=args)


def _safe_emit_len(content: str, in_thinking: bool) -> int:
    """Return the prefix length safe to emit without splitting a partial tag.

    If ``content``'s tail could be the start of the *next* tag we'll have
    to detect, hold those trailing characters back so a future delta can
    complete them. ``in_thinking`` selects which tag to watch for.
    """

    target = THINKING_CLOSE if in_thinking else THINKING_OPEN
    max_partial = min(len(target) - 1, len(content))
    for i in range(max_partial, 0, -1):
        if content.endswith(target[:i]):
            return len(content) - i
    return len(content)


def _split_thinking_stream(
    fragment: str,
    in_thinking: bool,
):
    """Yield ``(text, is_thinking, new_state)`` triples for a stream chunk."""

    cursor = 0
    while cursor < len(fragment):
        if in_thinking:
            close_idx = fragment.find(THINKING_CLOSE, cursor)
            if close_idx < 0:
                yield fragment[cursor:], True, True
                return
            yield fragment[cursor:close_idx], True, True
            cursor = close_idx + len(THINKING_CLOSE)
            in_thinking = False
        else:
            open_idx = fragment.find(THINKING_OPEN, cursor)
            if open_idx < 0:
                yield fragment[cursor:], False, False
                return
            yield fragment[cursor:open_idx], False, False
            cursor = open_idx + len(THINKING_OPEN)
            in_thinking = True


register_provider("llm", "openai_compat", OpenAICompatLLMProvider)


_: Optional[LLMProvider] = None  # type: ignore[assignment]


__all__ = ["OpenAICompatLLMProvider"]
