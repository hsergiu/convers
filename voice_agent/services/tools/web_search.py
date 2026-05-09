"""Web-search tool — Brave + SearxNG racing, results split by source.

Per `MODULARIZATION_PLAN.md` §5 Phase 8 (still applicable per §16.9): two
providers race to first response, with rate-limit awareness. SearxNG can
self-host so it never needs an API key; Brave gives sharper rankings
when its key is present. If both are unavailable we return an explicit
"no providers configured" error rather than silently no-op-ing.

Each result is tagged ``source="reddit"`` (community discussion) or
``source="web"`` (general sources) so the LLM can frame the citation
accordingly. SearxNG uses its per-result ``engine`` field; Brave hits
are URL-classified (``reddit.com`` → reddit). The tool response groups
hits into the two buckets, capped at ``limit`` per bucket independently.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from voice_agent.contracts.tools import ToolHandler
from voice_agent.contracts.types import Tool

LOGGER = logging.getLogger(__name__)

# Per-turn / per-session call budgets. A misbehaving model can otherwise
# loop on web_search forever. Voice users fire fewer searches than chat
# users (turns are short), so 3/turn covers "main + 1 follow-up + 1
# retry" and 15/session is a generous ceiling.
_PER_TURN_BUDGET = 3
_PER_SESSION_BUDGET = 15


# Snippet character cap before the result is shown to the LLM. Reddit
# threads in particular can return paragraph-long content that bloats
# the prompt; 250 chars is plenty for the LLM to judge relevance.
_SNIPPET_MAX_CHARS = 250


_SCHEMA = Tool(
    name="web_search",
    description=(
        "Search the public web for up-to-date information. ALWAYS invoke "
        "when the user explicitly asks you to search, look up, google, "
        "check Reddit, or verify something — even if you might know the "
        "answer from training. Also invoke when the answer might depend "
        "on facts more recent than your training cutoff.\n\n"
        "Emit the tool call directly — do NOT preface it with a spoken "
        "acknowledgement. The agent speaks an acknowledgement to the "
        "user independently when it dispatches the call, so adding one "
        "in your reply just causes the tool call to be skipped on small "
        "models.\n\n"
        "The result splits hits into two buckets:\n"
        "  * 'reddit' — community discussion (opinions, personal experience, "
        "anecdotes). Treat as informal and cite as such.\n"
        "  * 'web' — general sources (articles, docs, reference). Treat as "
        "more authoritative.\n"
        "When using a fact, cite its URL and indicate which kind of source "
        "you drew it from (\"a Reddit thread suggests…\" vs. \"per a 2024 "
        "article…\")."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "limit": {
                "type": "integer",
                "description": (
                    "Maximum number of results to return per bucket "
                    "(default 5; reddit and web are capped independently)."
                ),
                "default": 5,
            },
        },
        "required": ["query"],
    },
)


def _truncate_snippet(text: str) -> str:
    """Cap snippet length so a paragraph-long Reddit hit doesn't bloat
    the prompt. Cuts at the last whole word to avoid mid-word ellipsis."""

    if len(text) <= _SNIPPET_MAX_CHARS:
        return text
    head = text[: _SNIPPET_MAX_CHARS - 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    return cut.rstrip(",.;:") + "…"


def _classify_source(url: str, engine: str = "") -> str:
    """Decide whether a result is from Reddit or general web.

    Engine name (when SearxNG is the backend) is the strongest signal;
    otherwise URL-detect ``reddit.com`` so Brave hits are still tagged.
    """

    if engine and engine.lower() == "reddit":
        return "reddit"
    url_lower = url.lower() if url else ""
    # ``redd.it`` is Reddit's official short-link domain — Brave SERPs
    # surface it for direct-link results so we can't only check
    # ``reddit.com``.
    if any(d in url_lower for d in ("reddit.com", "redd.it")):
        return "reddit"
    return "web"


class WebSearchTool:
    """Race Brave and SearxNG; return whichever responds first."""

    name = "web_search"

    def __init__(
        self,
        *,
        brave_api_key: Optional[str] = None,
        searxng_url: Optional[str] = None,
        timeout: float = 5.0,
        memory_store: Optional[Any] = None,
        private: bool = False,
    ) -> None:
        """``memory_store`` is the optional ingest target. When provided
        and the store exposes ``embed_and_store_raw`` (the SQLiteRAG
        helper), each result snippet is fire-and-forget embedded into
        long-term memory so future RAG queries can recall it. Other
        memory backends are accepted but ignored — the tool does no
        more than log "store does not support raw ingest" once.

        ``private=True`` suppresses the ingest path entirely — used
        when the user passes ``--private`` so search history doesn't
        leak into long-term memory."""

        self.schema = _SCHEMA
        self._brave_key = brave_api_key
        self._searxng_url = (searxng_url or "").rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._memory_store = memory_store
        self._private = private
        self._per_turn_calls: int = 0
        self._per_session_calls: int = 0
        # One-shot warning if the configured memory store lacks the
        # raw-ingest helper. We don't want to spam this per-call.
        self._warned_no_raw_ingest: bool = False
        # Outstanding fire-and-forget ingest tasks. Drained on teardown
        # with a short wall-clock cap so a clean shutdown doesn't lose
        # the ingest of the user's last search — without that drain,
        # the orphan task fires the "Task was destroyed but it is
        # pending!" warning and the embedder write is silently dropped.
        self._pending_ingest: "set[asyncio.Task]" = set()

    @classmethod
    def from_env(
        cls,
        timeout: float = 5.0,
        *,
        memory_store: Optional[Any] = None,
        private: bool = False,
    ) -> "WebSearchTool":
        return cls(
            brave_api_key=os.getenv("BRAVE_API_KEY") or os.getenv("VOICE_AGENT_SEARCH_API_KEY"),
            searxng_url=os.getenv("SEARXNG_URL"),
            timeout=timeout,
            memory_store=memory_store,
            private=private,
        )

    def begin_turn(self) -> None:
        """Reset the per-turn call counter. Called by the orchestrator at
        the start of each user turn (via ``ToolRegistry.begin_turn``).
        The per-session counter is *not* reset — it accumulates for the
        life of the agent process."""

        self._per_turn_calls = 0

    def has_providers(self) -> bool:
        """True iff at least one search backend is configured."""

        return bool(self._brave_key or self._searxng_url)

    async def call(self, arguments: Dict[str, Any]) -> Any:
        query = (arguments or {}).get("query", "").strip()
        if not query:
            return {"error": "missing required 'query' argument"}
        # Floor at 1: an LLM that supplies ``0`` or a negative is almost
        # certainly malformed — without the floor, ``count=-2`` reaches
        # Brave and `[:limit]` slicing silently drops the last bucket
        # entry. Better to get something back than burn the call.
        limit = max(1, int(arguments.get("limit", 5) or 5))

        # Budget gate. Returning a structured error (rather than
        # silently failing) gives the LLM an explicit "stop searching"
        # signal so it can answer from existing context instead of
        # looping forever on a topic the search can't resolve.
        if self._per_turn_calls >= _PER_TURN_BUDGET:
            return {
                "error": "search budget exhausted for this turn",
                "per_turn_used": self._per_turn_calls,
                "per_turn_budget": _PER_TURN_BUDGET,
                "per_session_remaining": max(
                    0, _PER_SESSION_BUDGET - self._per_session_calls
                ),
            }
        if self._per_session_calls >= _PER_SESSION_BUDGET:
            return {
                "error": "search budget exhausted for this session",
                "per_session_budget": _PER_SESSION_BUDGET,
            }
        self._per_turn_calls += 1
        self._per_session_calls += 1

        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)

        coros = []
        if self._brave_key:
            coros.append(("brave", self._brave_search(query, limit)))
        if self._searxng_url:
            coros.append(("searxng", self._searxng_search(query, limit)))

        if not coros:
            return {
                "error": (
                    "no search providers configured. Set BRAVE_API_KEY or SEARXNG_URL."
                )
            }

        # First non-empty result wins. We use ``as_completed`` so we can
        # observe the loser *before* deciding whether to cancel — that
        # avoids the bug where a fast empty result from one backend
        # shadowed a slow-but-good response from the other (the previous
        # version cancelled pending tasks before awaiting them, which
        # surfaced ``CancelledError`` on the await and lost the result).
        tasks = {asyncio.create_task(c, name=name): name for name, c in coros}

        winner_name = ""
        results: List[Dict[str, Any]] = []
        winner_exc: Optional[Exception] = None

        for task in asyncio.as_completed(tasks.keys()):
            try:
                hits = await task
            except Exception as exc:
                winner_exc = exc
                continue
            if hits:
                # Identify the actual task object — ``as_completed`` returns
                # a new coroutine wrapping the original task, so look up by
                # whichever original task is now ``done``.
                for original, name in tasks.items():
                    if original.done() and not original.cancelled():
                        try:
                            if original.result() == hits:
                                winner_name = name
                                break
                        except Exception:
                            continue
                results = hits
                break

        # Cancel anything still in flight to free connections — by here
        # we either have results OR all tasks have errored, so we're not
        # stranding a slower-but-valid response.
        for task in tasks:
            if not task.done():
                task.cancel()

        if not results and winner_exc is not None:
            return {"error": f"search failed: {winner_exc}"}

        # Bucket by source. We over-fetched (limit*2 internally) so each
        # bucket can independently be capped at ``limit`` rather than
        # competing for the same N slots — otherwise a query that returns
        # 5 reddit + 5 web hits would arbitrarily drop one bucket.
        reddit_hits = [r for r in results if r.get("source") == "reddit"]
        web_hits = [r for r in results if r.get("source") != "reddit"]
        reddit_capped = reddit_hits[:limit]
        web_capped = web_hits[:limit]

        # Fire-and-forget ingest into the long-term store so future RAG
        # queries on similar topics can recall what we found. Off the
        # turn's critical path: the LLM has already seen the results,
        # the speaker has already spoken (or is in the middle of
        # speaking), and an embedder failure here doesn't propagate.
        #
        # Gate accepts EITHER ingest primitive: per-row ``embed_and_store_raw``
        # OR the batch ``embed_and_store_raw_batch``. ``_ingest_results``
        # picks whichever is available (preferring batch). Without this,
        # a future store implementing only the batch primitive would be
        # silently skipped despite supporting ingest.
        if not self._private and self._memory_store is not None:
            ingest_per_row = getattr(self._memory_store, "embed_and_store_raw", None)
            ingest_batch = getattr(self._memory_store, "embed_and_store_raw_batch", None)
            if callable(ingest_per_row) or callable(ingest_batch):
                task = asyncio.create_task(
                    self._ingest_results(
                        self._memory_store,
                        query=query,
                        reddit=reddit_capped,
                        web=web_capped,
                    )
                )
                self._pending_ingest.add(task)
                # Self-removing on completion — ``_pending_ingest`` is
                # only the set of in-flight ingests at any instant. The
                # callback runs on whatever loop completes the task.
                task.add_done_callback(self._pending_ingest.discard)
            elif not self._warned_no_raw_ingest:
                LOGGER.info(
                    "🔎 web_search results not ingested into memory: "
                    "store '%s' lacks embed_and_store_raw / "
                    "embed_and_store_raw_batch helper.",
                    getattr(self._memory_store, "name", type(self._memory_store).__name__),
                )
                self._warned_no_raw_ingest = True

        return {
            "provider": winner_name,
            "query": query,
            "reddit": reddit_capped,
            "web": web_capped,
            "total_results": len(reddit_capped) + len(web_capped),
        }

    async def _ingest_results(
        self,
        store: Any,
        *,
        query: str,
        reddit: List[Dict[str, Any]],
        web: List[Dict[str, Any]],
    ) -> None:
        """Embed each (title + snippet) pair into the memory store.

        One row per result. Title-and-snippet form a richer embedding
        target than either alone — the title disambiguates topic, the
        snippet carries the substance the LLM might want to recall.

        Prefers the store's batch primitive (``embed_and_store_raw_batch``)
        when available so a 10-result ingest pays one embedder roundtrip
        instead of ten — drops embedder occupancy from ~100 ms to
        ~15-25 ms, which matters because the next user turn's recall
        wants the embedder too. Falls back to per-row ``embed_and_store_raw``
        for stores that haven't grown the batch helper yet.
        """

        fetched_at = time.time()
        items: List[Dict[str, Any]] = []
        for hit in (*reddit, *web):
            text_parts = [hit.get("title") or "", hit.get("snippet") or ""]
            text = " — ".join(p.strip() for p in text_parts if p.strip())
            if not text:
                continue
            items.append({
                "text": text,
                "kind": "web_search",
                "role": "tool",
                "metadata": {
                    "source": hit.get("source") or "web",
                    "url": hit.get("url") or "",
                    "query": query,
                    "fetched_at": fetched_at,
                },
            })
        if not items:
            return

        batch = getattr(store, "embed_and_store_raw_batch", None)
        if callable(batch):
            try:
                await batch(items)
                return
            except Exception as exc:  # pragma: no cover - batch best-effort
                LOGGER.debug(
                    "web_search batch ingest failed (%s) — falling back to per-row",
                    exc,
                )

        # Fallback: per-row. Older stores or transient batch failure.
        per_row = getattr(store, "embed_and_store_raw", None)
        if not callable(per_row):
            return
        for item in items:
            try:
                await per_row(**item)
            except Exception as exc:  # pragma: no cover - ingest is best-effort
                LOGGER.debug(
                    "web_search ingest skipped (%s): %s",
                    (item.get("metadata") or {}).get("url"),
                    exc,
                )

    async def teardown(self) -> None:
        # Drain pending ingest tasks before closing the HTTP client so
        # we don't lose the ingest of the user's last search. Bounded
        # wall-clock so an unreachable embedder doesn't hang shutdown.
        if self._pending_ingest:
            pending = list(self._pending_ingest)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                LOGGER.debug(
                    "🔎 web_search teardown: %d ingest task(s) still pending after 2s",
                    len(self._pending_ingest),
                )
            self._pending_ingest.clear()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # --- Provider implementations --------------------------------------

    async def _brave_search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        """Brave doesn't separate Reddit results — they show up mixed in.
        Detect ``reddit.com`` URLs and tag those rows as ``source="reddit"``
        so the bucketing in :meth:`call` still gets a Reddit signal even
        when Brave wins the race."""

        assert self._client is not None
        url = "https://api.search.brave.com/res/v1/web/search"
        # Over-fetch so a Reddit-heavy SERP doesn't starve the web bucket
        # (and vice versa). Brave caps ``count`` at 20 on the free tier;
        # 2× limit is enough headroom without flirting with the cap.
        try:
            response = await self._client.get(
                url,
                params={"q": query, "count": min(limit * 2, 20)},
                headers={"X-Subscription-Token": self._brave_key},
            )
        except httpx.HTTPError as exc:
            LOGGER.debug("brave search failed: %s", exc)
            return []
        if response.status_code != 200:
            return []
        data = response.json()
        out: List[Dict[str, Any]] = []
        for it in (data.get("web") or {}).get("results", []):
            url_value = it.get("url") or ""
            out.append(
                {
                    "title": (it.get("title") or "").strip(),
                    "url": url_value,
                    "snippet": _truncate_snippet((it.get("description") or "").strip()),
                    "source": _classify_source(url_value),
                }
            )
        return out

    async def _searxng_search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        """SearxNG returns each result with an ``engine`` field naming
        which upstream produced it. ``reddit`` engine hits go into the
        Reddit bucket; everything else (google/bing/duckduckgo/wikipedia/
        …) is tagged as ``"web"``. Configure SearxNG with the reddit
        engine enabled to get a Reddit signal."""

        assert self._client is not None
        url = f"{self._searxng_url}/search"
        try:
            response = await self._client.get(
                url,
                params={"q": query, "format": "json"},
            )
        except httpx.HTTPError as exc:
            LOGGER.debug("searxng failed: %s", exc)
            return []
        if response.status_code != 200:
            return []
        data = response.json()
        # Over-fetch (2× limit) so each bucket can independently be capped
        # at ``limit``. SearxNG returns merged-and-ranked across engines,
        # so the top N of the raw list may be dominated by one source.
        out: List[Dict[str, Any]] = []
        for it in (data.get("results") or [])[: max(limit * 2, 10)]:
            url_value = it.get("url") or ""
            engine = (it.get("engine") or "").strip()
            out.append(
                {
                    "title": (it.get("title") or "").strip(),
                    "url": url_value,
                    "snippet": _truncate_snippet((it.get("content") or "").strip()),
                    "source": _classify_source(url_value, engine=engine),
                }
            )
        return out


__all__ = ["WebSearchTool", "_truncate_snippet", "_classify_source"]
