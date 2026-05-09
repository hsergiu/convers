"""LLM-prompted entity / relation extractor.

The "cheap viable" §3.6 extraction path: ask the same LLM that's already
configured for chat to emit a JSON record of entities + relations from the
last user/assistant exchange. We resist building a separate GLiNER+REBEL
pipeline until an eval harness shows the prompt-based extractor isn't
good enough — that's the rabbit hole the plan flags in §3.6 ("you'll add
complexity for vibes").

Runs as a fire-and-forget background coroutine after each turn so the
conversation loop never waits on extraction. Failed extractions log at
WARN; the next turn carries on with whatever context already exists.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from voice_agent.contracts.llm import LLMProvider
from voice_agent.contracts.memory import Entity, GraphStore, Relation
from voice_agent.contracts.types import Message

LOGGER = logging.getLogger(__name__)


_PROMPT_TEMPLATE = """\
You are an entity and relationship extractor for a voice assistant's
long-term memory. Read the latest exchange and emit a single JSON object
in this exact schema:

{{
  "entities": [
    {{"name": "string", "kind": "Person|Topic|Project|Preference|Place|Organization|Other", "properties": {{...optional...}}}}
  ],
  "relations": [
    {{"src": "entity name", "kind": "lower_snake_case verb", "dst": "entity name", "properties": {{...optional...}}}}
  ]
}}

Rules:
- Use ONLY entity names that appear in your "entities" list.
- Prefer canonical names ("Rust" not "rust language").
- Skip entities mentioned only as fillers ("thing", "stuff").
- Use "<= 6" entities and "<= 6" relations.
- If nothing important was discussed, return {{"entities": [], "relations": []}}.
- Output JSON only — no preamble, no commentary, no markdown fences.

Latest exchange:
USER: {user_text}
ASSISTANT: {assistant_text}
"""


# Strip Markdown code fences if the model insists on them.
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)
# Strip ``<think>…</think>`` so reasoning models (DeepSeek-R1, Qwen3) don't
# get their reasoning braces fed into the JSON parser. Non-greedy so
# multiple blocks each strip cleanly.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_balanced_object(text: str) -> Optional[str]:
    """Return the first balanced ``{…}`` substring, or ``None``.

    A bracket-balanced parser beats ``re.compile(r"\\{.*\\}", re.DOTALL)``
    here because the regex is greedy — when the model surrounds the JSON
    payload with prose containing braces (e.g. ``{summary} below``) the
    regex captures the full envelope and ``json.loads`` rejects it.
    """

    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                return text[start : i + 1]
    return None


class GraphExtractor:
    """Drives :class:`LLMProvider` to populate a :class:`GraphStore`."""

    def __init__(
        self,
        llm: LLMProvider,
        graph: GraphStore,
        *,
        enabled: bool = True,
        max_chars: int = 4000,
    ) -> None:
        self._llm = llm
        self._graph = graph
        self._enabled = enabled
        self._max_chars = max_chars

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def extract_and_upsert(self, user_text: str, assistant_text: str) -> int:
        """Run extraction; return the number of entities upserted."""

        if not self._enabled:
            return 0
        if not user_text and not assistant_text:
            return 0

        prompt = _PROMPT_TEMPLATE.format(
            user_text=_trim(user_text, self._max_chars // 2),
            assistant_text=_trim(assistant_text, self._max_chars // 2),
        )
        messages = [Message(role="user", content=prompt)]

        start = time.time()
        try:
            completion = await self._llm.complete(messages)
        except Exception as exc:
            LOGGER.warning("graph extraction LLM call failed: %s", exc)
            return 0
        LOGGER.debug("graph extraction LLM took %.2fs", time.time() - start)

        try:
            payload = _parse_json(completion.text)
        except ValueError as exc:
            LOGGER.warning("graph extraction returned non-JSON: %s", exc)
            return 0

        entities = payload.get("entities") if isinstance(payload, dict) else None
        relations = payload.get("relations") if isinstance(payload, dict) else None

        upserted = 0
        name_to_id: Dict[str, str] = {}

        if isinstance(entities, list):
            for raw in entities[:6]:
                ent = _entity_from_raw(raw)
                if ent is None:
                    continue
                ent_id = await self._graph.upsert_entity(ent)
                name_to_id[ent.name.lower()] = ent_id
                upserted += 1

        if isinstance(relations, list):
            for raw in relations[:6]:
                rel = await self._relation_with_stub_endpoints(raw, name_to_id)
                if rel is None:
                    continue
                await self._graph.upsert_relation(rel)

        if upserted:
            LOGGER.info("🕸️ graph extraction upserted %d entities", upserted)
        return upserted

    async def _relation_with_stub_endpoints(
        self,
        raw: Any,
        name_to_id: Dict[str, str],
    ) -> Optional[Relation]:
        """Build a ``Relation`` and lazily upsert any missing endpoint as a stub.

        Without this, a model that says *"User likes Rust"* in turn 1 and then
        *"User started using Cargo"* in turn 2 would silently lose the second
        relation because ``User`` isn't in turn 2's ``entities`` list. The
        graph already supports cross-turn references via the canonical id
        (``{kind}:{name}``); we just need to derive that id and, optionally,
        create a Topic-stub entity so renderings still resolve a name.
        """

        if not isinstance(raw, dict):
            return None
        src_name = (raw.get("src") or raw.get("source") or "").strip()
        dst_name = (raw.get("dst") or raw.get("target") or "").strip()
        kind = (raw.get("kind") or raw.get("relation") or "related_to").strip() or "related_to"
        if not src_name or not dst_name:
            return None

        src_id = await self._resolve_endpoint(src_name, name_to_id)
        dst_id = await self._resolve_endpoint(dst_name, name_to_id)
        props = raw.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        return Relation(src=src_id, kind=kind, dst=dst_id, properties=props)

    async def _resolve_endpoint(self, name: str, name_to_id: Dict[str, str]) -> str:
        key = name.lower()
        if key in name_to_id:
            return name_to_id[key]
        # Default kind: Topic. Upsert a stub so the rendering layer can
        # still find a display name. Idempotent — if the same id exists
        # with a different kind from a prior turn, ``ON CONFLICT`` updates
        # ``last_seen`` and refreshes the name.
        ent_id = f"topic:{key}"
        await self._graph.upsert_entity(
            Entity(id=ent_id, kind="Topic", name=name.title())
        )
        name_to_id[key] = ent_id
        return ent_id


# --- Parsing helpers --------------------------------------------------------


def _trim(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


def _parse_json(raw: str) -> Any:
    if not raw or not raw.strip():
        raise ValueError("empty extraction response")
    # Reasoning models (DeepSeek-R1, Qwen3-thinking, …) emit ``<think>``
    # blocks ahead of the answer; their inner braces look like a JSON
    # object to the regex below, so strip them first.
    text = _THINK_RE.sub("", raw)
    text = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        candidate = _extract_balanced_object(text)
        if candidate is None:
            raise ValueError("no JSON object found in response")
        return json.loads(candidate)


def _entity_from_raw(raw: Any) -> Optional[Entity]:
    if not isinstance(raw, dict):
        return None
    name = (raw.get("name") or "").strip()
    if not name:
        return None
    kind = (raw.get("kind") or "Topic").strip() or "Topic"
    props = raw.get("properties") or {}
    if not isinstance(props, dict):
        props = {}
    return Entity(
        id=f"{kind.lower()}:{name.lower()}",
        kind=kind,
        name=name,
        properties=props,
    )


__all__ = ["GraphExtractor"]
