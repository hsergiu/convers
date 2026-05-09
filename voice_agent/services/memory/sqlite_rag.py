"""SQLite + embedding-based RAG MemoryStore.

Extends the standard ``SQLiteMemoryStore`` schema with an
``embedding`` BLOB column. ``append()`` embeds the content at write
time via :class:`OllamaEmbedder`; ``search()`` returns top-k turns
that are semantically closest (cosine similarity) to a query string.

This is what makes the agent's context use efficient: the rolling
window stays small (last few turns for continuity), and ``search()``
pulls only the *relevant* slices of long-term history into each LLM
call. See ``AGENT_INTERNALS.md`` for the 3-layer memory design.

**General ingest** beyond conversation turns: :meth:`embed_and_store_raw`
is the underlying primitive used by tools (web_search, future
graph_query / vision-caption ingest, etc.) to make their outputs
recallable later. ``append`` is a thin wrapper that maps a
``ConversationEvent`` onto the raw helper.

**Schema migration**: ``events.embedding`` and ``events.metadata`` are
added with ``ALTER TABLE ... ADD COLUMN`` so an existing ``memory.db``
from the plain SQLite store keeps its rows. Old rows have ``embedding
IS NULL`` and are excluded from semantic search until backfilled (no
backfill script ships today — they'll just stay invisible to ``search``
while the new turns post-this-change are findable).

**Failure mode**: if the embedder is unreachable (Ollama down, model
not pulled), ``append`` logs a warning, stores the row with NULL
embedding, and continues. ``search`` returns an empty list. The
conversation flow never blocks on the embedder.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from voice_agent.contracts.memory import MemoryStore
from voice_agent.contracts.types import ConversationEvent, Message
from voice_agent.registry import register_provider
from voice_agent.services.memory.embedder import OllamaEmbedder

LOGGER = logging.getLogger(__name__)


_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    kind      TEXT NOT NULL,
    role      TEXT,
    content   TEXT,
    payload   TEXT NOT NULL,
    embedding BLOB,
    metadata  TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    content='events',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events
WHEN new.content IS NOT NULL AND new.content != ''
BEGIN
    INSERT INTO events_fts(rowid, content) VALUES (new.id, new.content);
END;
"""

# Roles that are worth embedding (skips system messages, tool dumps, etc.).
# Note: this gate applies only to ``append()`` — the more general
# ``embed_and_store_raw`` accepts any ``role`` and embeds whenever
# ``embed=True`` (default), so tool-result ingest is not bound by this list.
_RECALLABLE_ROLES = ("user", "assistant")
# Cap on how many embedded rows we cosine-similarity over per query.
# 5000 rows × 768 dims × 4 B ≈ 15 MB. The matmul is sub-millisecond.
# At ~30 turns/session × 10 sessions/day, this is ~3 weeks of history.
# For longer horizons, swap to an ANN index (later phase).
_MAX_RECALL_POOL = 5000


class SQLiteRAGMemoryStore:
    """Persistent memory with embedding-based semantic recall."""

    name = "sqlite_rag"

    def __init__(self) -> None:
        self._path: Optional[Path] = None
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = asyncio.Lock()
        self._max_chars: int = 4000
        self._embedder = OllamaEmbedder()
        self._embed_failures: int = 0  # cumulative; logged sparingly
        self._dim_mismatch_drops: int = 0  # rows whose embedding-dim != current
        # Cosine-similarity floor below which a hit is considered noise.
        # Dense-vector embedders like ``nomic-embed-text`` produce
        # similarity ~0.3-0.5 between unrelated turns, so the naive
        # ``sim > 0`` gate would surface 3 mediocre matches every
        # turn. 0.5 is a conservative starting floor; tune per model.
        self._recall_min_similarity: float = 0.5
        # Hybrid BM25 + dense recall (off by default; see
        # MemoryConfig.recall_hybrid). When on, ``search()`` runs a
        # parallel FTS5 query and fuses with the dense top-k via RRF.
        self._recall_hybrid: bool = False
        # Time-decay half-life on cosine similarity used for *ranking*
        # only — the raw-cosine floor (`recall_min_similarity`) still
        # gates which rows are eligible. A 30-day half-life means a
        # 30-day-old row scores ~37% of its raw cosine for ranking
        # purposes; a 60-day-old gets ~13%. ``None`` or ``<= 0``
        # disables decay entirely (back-compat default behavior). The
        # split rank-vs-filter is intentional: old-but-strong hits
        # remain reachable when nothing fresher beats them; new rows
        # of similar cosine displace them.
        self._recall_half_life_days: Optional[float] = None

    # --- Lifecycle ---------------------------------------------------

    async def setup(self, cfg: Dict[str, Any]) -> None:
        raw_path = cfg.get("path") or "./voice_agent_memory.db"
        self._path = Path(raw_path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_chars = int(cfg.get("max_chars", 4000))
        try:
            self._recall_min_similarity = float(cfg.get("recall_min_similarity", 0.5))
        except (TypeError, ValueError):
            self._recall_min_similarity = 0.5
        self._recall_hybrid = bool(cfg.get("recall_hybrid", False))
        try:
            half_life_raw = cfg.get("recall_half_life_days")
            if half_life_raw is None:
                self._recall_half_life_days = None
            else:
                v = float(half_life_raw)
                self._recall_half_life_days = v if v > 0 else None
        except (TypeError, ValueError):
            self._recall_half_life_days = None

        loop = asyncio.get_running_loop()
        self._conn = await loop.run_in_executor(None, self._open_conn)

        # Embedder is optional from the agent's perspective — failures
        # in setup are logged but don't break startup; ``append`` will
        # store NULL embeddings until the embedder works.
        embedder_cfg = cfg.get("embedder") or {}
        embedder_ok = False
        embedder_dim: Optional[int] = None
        try:
            await self._embedder.setup(embedder_cfg)
            # Boot-time health check: a single embed call confirms
            # Ollama is reachable AND the model is pulled. Without
            # this the operator only learns about the failure mid-
            # conversation when the first user turn would have
            # triggered a recall. The probe is a single HTTP roundtrip
            # to localhost (~10–50 ms warm, longer if model isn't
            # loaded yet — but that's a cost we'd pay anyway).
            probe = await self._embedder.encode(["health"])
            embedder_dim = int(probe.shape[1]) if probe.size else None
            embedder_ok = embedder_dim is not None
        except Exception as exc:
            LOGGER.warning(
                "🧬 embedder unavailable at boot (%s) — semantic recall "
                "disabled, history still persists. Pull `ollama pull %s` "
                "to enable.", exc, embedder_cfg.get("model", "nomic-embed-text"),
            )

        LOGGER.info(
            "🧠 SQLiteRAGMemoryStore ready (path=%s, embedder=%s%s)",
            self._path,
            "✅" if embedder_ok else "❌",
            f" dim={embedder_dim}" if embedder_dim else "",
        )

    def _open_conn(self) -> sqlite3.Connection:
        # See SQLiteMemoryStore for the threading rationale.
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        # WAL journal mode lets a reader (e.g., the developer poking at
        # the DB with the sqlite3 CLI while the agent runs) coexist
        # with writers. ``busy_timeout`` makes the agent wait briefly
        # rather than crashing with SQLITE_BUSY when locks contend
        # (e.g., a concurrent CLI checkpoint). Both are stable across
        # SQLite versions and cost ~nothing for our write rate.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(_BASE_SCHEMA)
        # Add embedding/metadata columns if upgrading an existing DB.
        # ALTER ADD COLUMN is a no-op if the column already exists at
        # the SQLite level — except SQLite doesn't have IF NOT EXISTS
        # for columns, so we probe with PRAGMA first.
        cols = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
        if "embedding" not in cols:
            conn.execute("ALTER TABLE events ADD COLUMN embedding BLOB")
        if "metadata" not in cols:
            conn.execute("ALTER TABLE events ADD COLUMN metadata TEXT")
        # Index on (kind, ts) so kind-filtered TTL queries (e.g.,
        # web_search rows newer than 30 days) don't full-scan the table
        # once volume grows. Existing role-filtered queries pay nothing —
        # SQLite picks the index only when it's selective.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS events_kind_ts ON events(kind, ts DESC)"
        )
        conn.commit()
        return conn

    async def teardown(self) -> None:
        await self._embedder.teardown()
        if self._conn is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._conn.close)
            self._conn = None

    # --- Ingest ------------------------------------------------------

    async def append(self, evt: ConversationEvent) -> None:
        """Conversation-event ingest path (MemoryStore protocol).

        Thin wrapper over :meth:`embed_and_store_raw`. Decides whether to
        embed based on the role gate (``_RECALLABLE_ROLES``) and preserves
        the existing on-disk shape: the full ``evt.payload`` JSON lands
        in the ``payload`` column; ``metadata`` stays NULL.
        """

        if self._conn is None:
            raise RuntimeError("SQLiteRAGMemoryStore.setup() was not awaited")

        role = evt.payload.get("role") or (
            evt.kind if evt.kind in ("user", "assistant", "system") else None
        )
        content = evt.payload.get("text") or evt.payload.get("content") or ""
        embed = bool(content) and role in _RECALLABLE_ROLES

        await self.embed_and_store_raw(
            text=content,
            kind=evt.kind,
            role=role,
            payload=evt.payload,
            timestamp=evt.timestamp,
            embed=embed,
        )

    async def embed_and_store_raw(
        self,
        text: str,
        *,
        kind: str,
        role: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
        embed: bool = True,
    ) -> None:
        """Embed ``text`` and persist a row with arbitrary kind/metadata.

        General ingest primitive used both by :meth:`append` (conversation
        turns) and by tools that want their outputs recallable later
        (web_search results, vision captions, etc.). Embedding is
        best-effort: a failure stores the row with NULL embedding (still
        keyword-searchable, invisible to semantic ``search``).

        ``payload`` lands in the ``payload`` column verbatim. If omitted,
        a synthesized payload is written so the row is self-describing
        (`{"text": ..., "metadata": ...}`). ``metadata`` is also written
        as a separate JSON column so callers can query it without parsing
        ``payload``.
        """

        if self._conn is None:
            raise RuntimeError("SQLiteRAGMemoryStore.setup() was not awaited")

        ts = (
            timestamp.timestamp()
            if timestamp
            else datetime.now(timezone.utc).timestamp()
        )

        if payload is None:
            synth_payload: Dict[str, Any] = {"text": text}
            if metadata:
                synth_payload["metadata"] = metadata
            payload_json = json.dumps(synth_payload, default=str)
        else:
            payload_json = json.dumps(payload, default=str)

        metadata_json = json.dumps(metadata, default=str) if metadata else None

        embedding_blob = await self._embed_text(text) if (embed and text) else None

        loop = asyncio.get_running_loop()
        async with self._lock:
            await loop.run_in_executor(
                None,
                self._insert,
                ts,
                kind,
                role,
                text,
                payload_json,
                embedding_blob,
                metadata_json,
            )

    async def _embed_text(self, text: str) -> Optional[bytes]:
        """Embed a single string; log+swallow on failure.

        Failures fall back to NULL so the caller still persists the row
        (keyword-searchable). Failure counter throttles log spam.
        """

        try:
            vec = await self._embedder.encode([text])
        except Exception as exc:
            self._embed_failures += 1
            if self._embed_failures == 1 or self._embed_failures % 50 == 0:
                LOGGER.warning(
                    "🧬 embedder unavailable (cumulative: %d): %s. "
                    "Rows still persist; semantic search is disabled "
                    "until the embedder works.",
                    self._embed_failures,
                    exc,
                )
            return None
        if not vec.size:
            return None
        return vec[0].astype(np.float32, copy=False).tobytes()

    async def embed_and_store_raw_batch(
        self,
        items: List[Dict[str, Any]],
    ) -> None:
        """Batched ingest — one embedder roundtrip + one SQLite commit for N rows.

        Each item is a dict with the same keyword-arg shape as
        :meth:`embed_and_store_raw` (``text``, ``kind``, ``role``,
        ``payload``, ``metadata``, ``timestamp``, ``embed``). For a
        web_search ingest with ~10 results, this drops embedder occupancy
        from ~100 ms (10 × 10 ms serial) to ~15-25 ms (one batch call).
        Less critically, all rows commit in one SQLite transaction.

        On embedder failure all rows persist with NULL embedding — same
        fallback as the per-row path. Items with empty ``text`` or
        ``embed=False`` skip the embedder entirely.
        """

        if self._conn is None:
            raise RuntimeError("SQLiteRAGMemoryStore.setup() was not awaited")
        if not items:
            return

        # Partition: which items want embeds, which are already NULL.
        to_embed_idx: List[int] = []
        to_embed_text: List[str] = []
        for i, item in enumerate(items):
            text = item.get("text") or ""
            if item.get("embed", True) and text:
                to_embed_idx.append(i)
                to_embed_text.append(text)

        embeddings: List[Optional[bytes]] = [None] * len(items)
        if to_embed_text:
            try:
                vec = await self._embedder.encode(to_embed_text)
            except Exception as exc:
                self._embed_failures += 1
                if self._embed_failures == 1 or self._embed_failures % 50 == 0:
                    LOGGER.warning(
                        "🧬 embedder unavailable for batch (cumulative: %d): %s. "
                        "Rows persist with NULL embedding.",
                        self._embed_failures,
                        exc,
                    )
                vec = None
            if vec is not None and vec.size:
                for j, idx in enumerate(to_embed_idx):
                    if j < vec.shape[0]:
                        embeddings[idx] = (
                            vec[j].astype(np.float32, copy=False).tobytes()
                        )
                # Short-rows path: a partial-success embedder returned fewer
                # vectors than inputs. The trailing items land with NULL
                # embedding (matches per-row fail-soft semantics) but the
                # ``_embed_failures`` counter must reflect the under-fill —
                # otherwise the snapshot counter under-reports and an
                # operator can't tell the embedder is degraded.
                shortfall = len(to_embed_text) - int(vec.shape[0])
                if shortfall > 0:
                    self._embed_failures += shortfall
                    if self._embed_failures == shortfall or self._embed_failures % 50 == 0:
                        LOGGER.warning(
                            "🧬 batch embedder returned %d of %d vectors "
                            "(cumulative failures: %d). Trailing rows "
                            "persist with NULL embedding.",
                            int(vec.shape[0]),
                            len(to_embed_text),
                            self._embed_failures,
                        )

        # Build all rows, then commit in one transaction.
        now_ts = datetime.now(timezone.utc).timestamp()
        rows: List[Tuple[Any, ...]] = []
        for i, item in enumerate(items):
            text = item.get("text") or ""
            kind = item.get("kind") or "raw"
            role = item.get("role")
            timestamp = item.get("timestamp")
            ts = timestamp.timestamp() if timestamp else now_ts
            payload = item.get("payload")
            metadata = item.get("metadata")
            if payload is None:
                synth: Dict[str, Any] = {"text": text}
                if metadata:
                    synth["metadata"] = metadata
                payload_json = json.dumps(synth, default=str)
            else:
                payload_json = json.dumps(payload, default=str)
            metadata_json = (
                json.dumps(metadata, default=str) if metadata else None
            )
            rows.append(
                (ts, kind, role, text, payload_json, embeddings[i], metadata_json)
            )

        loop = asyncio.get_running_loop()
        async with self._lock:
            await loop.run_in_executor(None, self._insert_many, rows)

    def _insert_many(self, rows: List[Tuple[Any, ...]]) -> None:
        assert self._conn is not None
        self._conn.executemany(
            """
            INSERT INTO events (ts, kind, role, content, payload, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def _insert(
        self,
        ts: float,
        kind: str,
        role: Optional[str],
        content: str,
        payload: str,
        embedding: Optional[bytes],
        metadata: Optional[str],
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO events (ts, kind, role, content, payload, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, kind, role, content, payload, embedding, metadata),
        )
        self._conn.commit()

    # --- Recent (rolling rehydration on boot) ------------------------

    async def recent(self, budget_tokens: int) -> List[Message]:
        if self._conn is None:
            raise RuntimeError("SQLiteRAGMemoryStore.setup() was not awaited")

        loop = asyncio.get_running_loop()
        async with self._lock:
            newest_first: List[Tuple[str, str]] = await loop.run_in_executor(
                None,
                self._fetch_recent,
                max(2 * budget_tokens // 50, 100),
            )

        out: List[Message] = []
        used = 0
        for role, content in newest_first:
            cost = len(content)
            if out and used + cost > budget_tokens:
                break
            out.append(Message(role=role, content=content))
            used += cost
        out.reverse()
        return out

    def _fetch_recent(self, limit: int) -> List[Tuple[str, str]]:
        assert self._conn is not None
        # ``tool`` is included so end-of-session reflection handlers
        # (agent beliefs, user profile) can see what the agent searched
        # for and what came back. Without it, the reflection prompt has
        # no way to evaluate whether new beliefs are evidence-backed.
        cursor = self._conn.execute(
            """
            SELECT role, content FROM events
            WHERE role IN ('user','assistant','system','tool')
              AND content IS NOT NULL AND content != ''
            ORDER BY ts DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return list(cursor.fetchall())

    # --- Semantic search (the main RAG entry point) ------------------

    async def search(
        self,
        query: str,
        k: int = 8,
        *,
        kinds: Optional[Tuple[str, ...]] = None,
        max_age_days: Optional[float] = None,
    ) -> List[Message]:
        """Top-k semantically-similar past rows (cosine similarity).

        Default mode (dense-only): returns at most ``k`` rows whose cosine
        similarity to the query is ≥ ``recall_min_similarity``. Rows whose
        embedding dim doesn't match the current embedder's output dim
        (e.g. after a model swap) are skipped — see :meth:`snapshot` for
        the drop counter.

        Hybrid mode (``recall_hybrid=True``): runs dense + FTS5 BM25 in
        parallel and fuses via Reciprocal Rank Fusion. The similarity
        floor is bypassed — BM25 hits can rescue rows that score below
        the dense floor (proper nouns, lexically-rare anchors). The cost
        is one additional FTS5 query (~1-3 ms on 5k rows).

        The caller (the agent's prompt builder) is expected to dedup
        hits against rows already in the rolling-memory snapshot — see
        ``_build_llm_messages_async`` in agent.py.

        ``kinds=None`` (default) preserves backwards-compatible
        behavior: filters by ``role IN ('user', 'assistant')`` so only
        conversation messages are returned. Passing an explicit tuple
        switches to a kind-based filter (e.g., ``kinds=("web_search",)``
        for tool-result recall) — no role restriction is applied.

        ``max_age_days``, when set, drops rows older than the window
        (used for time-decay on web-search rows; conversation messages
        are typically queried with no TTL).
        """

        if self._conn is None or not query or not query.strip():
            return []
        # Empty kinds tuple would build ``kind IN ()`` which SQLite rejects
        # as a syntax error. Treat it as "no kinds matched" and short-circuit.
        if kinds is not None and len(kinds) == 0:
            return []
        if k <= 0:
            return []

        if self._recall_hybrid:
            return await self._search_hybrid(query.strip(), k, kinds, max_age_days)

        # Embed the query. If embedder is down, return empty —
        # consumer (prompt builder) renders nothing and we silently
        # fall back to "rolling-only" memory.
        try:
            vec = await self._embedder.encode([query.strip()])
        except Exception as exc:
            LOGGER.debug("🧬 embedder unavailable for search: %s", exc)
            return []
        if vec.size == 0:
            return []
        q_emb = vec[0].astype(np.float32, copy=False)
        q_dim = q_emb.size

        loop = asyncio.get_running_loop()
        async with self._lock:
            rows = await loop.run_in_executor(
                None,
                self._fetch_embedded,
                _MAX_RECALL_POOL,
                kinds,
                max_age_days,
            )
        if not rows:
            return []

        # Build matrix; rows where the embedding is the wrong dim
        # (e.g., model swapped) are dropped and counted. ``np.frombuffer``
        # is a zero-copy view; we copy via ``np.array(...)`` so the lock
        # release doesn't risk the underlying bytes being GC'd.
        kept_rows: List[Tuple[str, str]] = []
        emb_list: List[np.ndarray] = []
        ts_list: List[float] = []
        dim_dropped_this_call = 0
        for _row_id, role, content, emb_bytes, ts in rows:
            if not emb_bytes:
                continue
            try:
                arr = np.frombuffer(emb_bytes, dtype=np.float32)
            except ValueError:
                continue
            if arr.size != q_dim:
                dim_dropped_this_call += 1
                continue
            emb_list.append(np.array(arr, copy=True))
            kept_rows.append((role, content))
            ts_list.append(float(ts))

        if dim_dropped_this_call:
            prev_total = self._dim_mismatch_drops
            self._dim_mismatch_drops += dim_dropped_this_call
            # Log only when the count first becomes non-zero — operator
            # learns about model-swap fallout once, not every turn.
            if prev_total == 0:
                LOGGER.warning(
                    "🧬 dropped %d embedded rows from semantic search due to "
                    "dim mismatch (current embedder dim=%d). Probably an "
                    "embedding-model change since those rows were written. "
                    "To clear: DELETE FROM events WHERE length(embedding) != %d.",
                    dim_dropped_this_call, q_dim, q_dim * 4,  # 4 bytes per float32
                )

        if not emb_list:
            return []

        emb_matrix = np.vstack(emb_list)  # (n, dim)
        # Both q_emb and stored embeddings are L2-normalized at write
        # time, so cosine reduces to a dot product.
        sims = emb_matrix @ q_emb
        # Time-decay: rank by ``sims * decay(age)``, filter by ``sims``
        # (raw). Old strong hits stay reachable when nothing fresher
        # outranks them; among similar-cosine candidates the fresher one
        # wins. Disabled when half-life is None (back-compat).
        rank_scores = self._apply_age_decay(sims, np.asarray(ts_list, dtype=np.float64))
        # argpartition is O(n) for top-k vs. argsort's O(n log n).
        top_k = min(k, rank_scores.size)
        if top_k <= 0:
            return []
        idx = np.argpartition(-rank_scores, top_k - 1)[:top_k]
        idx = idx[np.argsort(-rank_scores[idx])]
        return [
            Message(role=kept_rows[i][0], content=kept_rows[i][1])
            for i in idx
            if sims[i] >= self._recall_min_similarity
        ]

    async def _search_hybrid(
        self,
        query: str,
        k: int,
        kinds: Optional[Tuple[str, ...]],
        max_age_days: Optional[float],
    ) -> List[Message]:
        """Run dense + BM25 in parallel and fuse via RRF.

        Over-fetches ``candidate_n = max(3*k, 30)`` from each ranker so
        the fusion has room to surface rows that one ranker missed.
        Score is ``Σ 1/(60 + rank_i)`` over the two lists; this is the
        standard RRF constant (originally from Cormack et al. 2009)
        and tolerates wildly different score scales between dense
        cosine and BM25 rank — that's the whole point of RRF.

        When the embedder is unreachable, falls back to BM25-only so
        the agent doesn't lose recall entirely. When BM25 returns
        nothing (query has no usable tokens), falls back to dense-only
        with the standard floor — that branch is essentially the
        non-hybrid path with the same guarantees.
        """

        candidate_n = max(3 * k, 30)
        loop = asyncio.get_running_loop()

        # Embed the query (may fail; we still have the BM25 fallback).
        q_emb: Optional[np.ndarray] = None
        try:
            vec = await self._embedder.encode([query])
            if vec.size:
                q_emb = vec[0].astype(np.float32, copy=False)
        except Exception as exc:
            LOGGER.debug("🧬 embedder unavailable for hybrid search: %s", exc)

        # Dense fetch + FTS5 — sequential under the same lock acquire.
        # We tried ``asyncio.gather`` here but two ``run_in_executor`` calls
        # on the same ``sqlite3.Connection`` from different default-executor
        # threads can race: pysqlite serializes per-connection, so the
        # "parallel" was illusory, and concurrent execution can surface
        # ``OperationalError: database is locked``. Sequencing costs ~1-3 ms
        # (the FTS5 query) on top of the dense fetch — well under budget.
        async with self._lock:
            dense_rows = await loop.run_in_executor(
                None,
                self._fetch_embedded,
                _MAX_RECALL_POOL,
                kinds,
                max_age_days,
            )
            bm25_rows = await loop.run_in_executor(
                None,
                self._fts5_search,
                query,
                candidate_n,
                kinds,
                max_age_days,
            )

        # Score dense candidates (top-N by similarity, no floor — the
        # BM25 signal is what makes the floor unnecessary in hybrid mode).
        # Time-decay caveat: in hybrid mode, the decay multiplier is
        # NOT applied here. RRF fusion (`1/(60 + rank)`) compresses the
        # dense list's per-row spread to ~1/61 → 1/90 (≈30%); applying
        # decay only to the dense ranker would be largely cancelled by
        # the BM25 ranker, which still surfaces old rows it scores well.
        # Honest behavior: dense-only mode (the default) gets full
        # decay; hybrid mode does not. Fixing this properly requires
        # fetching ``ts`` for BM25 rows too and applying decay
        # post-RRF — separate refactor.
        dense_ranked: List[Tuple[int, str, str]] = []
        if dense_rows and q_emb is not None:
            kept: List[Tuple[int, str, str]] = []
            emb_list: List[np.ndarray] = []
            q_dim = q_emb.size
            for row_id, role, content, emb_bytes, _ts in dense_rows:
                if not emb_bytes:
                    continue
                try:
                    arr = np.frombuffer(emb_bytes, dtype=np.float32)
                except ValueError:
                    continue
                if arr.size != q_dim:
                    continue
                emb_list.append(np.array(arr, copy=True))
                kept.append((row_id, role, content))
            if emb_list:
                emb_matrix = np.vstack(emb_list)
                sims = emb_matrix @ q_emb
                top_n = min(candidate_n, sims.size)
                idx = np.argpartition(-sims, top_n - 1)[:top_n]
                idx = idx[np.argsort(-sims[idx])]
                dense_ranked = [kept[i] for i in idx]

        # If both rankers came back empty, nothing to return.
        if not dense_ranked and not bm25_rows:
            return []

        # RRF fusion. Both lists are already in best-first order.
        rrf_k = 60
        scores: Dict[int, float] = {}
        row_data: Dict[int, Tuple[str, str]] = {}
        for rank, (rid, role, content) in enumerate(dense_ranked, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
            row_data[rid] = (role, content)
        for rank, (rid, role, content) in enumerate(bm25_rows, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
            row_data.setdefault(rid, (role, content))

        if not scores:
            return []
        fused = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [
            Message(role=row_data[rid][0], content=row_data[rid][1])
            for rid, _ in fused
        ]

    def _apply_age_decay(
        self, sims: np.ndarray, ts: np.ndarray, *, now: Optional[float] = None
    ) -> np.ndarray:
        """Multiply cosine similarities by an age-decay factor for ranking.

        Returns ``sims`` unchanged when ``recall_half_life_days`` is
        unset or non-positive — disables decay (back-compat default).
        Otherwise: ``score = sims * exp(-age_days / half_life)``.
        ``now`` is injectable for deterministic tests; defaults to wall
        clock.
        """

        half_life = self._recall_half_life_days
        if half_life is None or half_life <= 0 or sims.size == 0:
            return sims
        if now is None:
            now = datetime.now(timezone.utc).timestamp()
        age_days = np.clip((now - ts) / 86400.0, 0.0, None)
        decay = np.exp(-age_days / half_life)
        return sims * decay

    def _fetch_embedded(
        self,
        limit: int,
        kinds: Optional[Tuple[str, ...]] = None,
        max_age_days: Optional[float] = None,
    ) -> List[Tuple[int, str, str, Optional[bytes], float]]:
        """Fetch up to ``limit`` embedded rows, ordered newest-first.

        Returns ``(id, role, content, embedding, ts)`` tuples — the row
        id is included so the hybrid path can RRF-fuse across rankers
        without a second lookup; ``ts`` (Unix epoch seconds) feeds the
        time-decay multiplier in :meth:`search` / :meth:`_search_hybrid`.

        ``kinds=None`` keeps the historical filter (``role IN
        ('user','assistant')``) so existing prompt-builder calls return
        the same set of rows. Passing ``kinds`` switches to a kind-based
        filter and drops the role restriction.

        Tiebreaker on ``id DESC`` so rows with identical timestamps sort
        in deterministic insertion order.
        """

        assert self._conn is not None

        where: List[str] = [
            "content IS NOT NULL",
            "content != ''",
            "embedding IS NOT NULL",
        ]
        params: List[Any] = []

        if kinds is None:
            where.append("role IN ('user', 'assistant')")
        else:
            placeholders = ",".join("?" * len(kinds))
            where.append(f"kind IN ({placeholders})")
            params.extend(kinds)

        if max_age_days is not None:
            cutoff = datetime.now(timezone.utc).timestamp() - (max_age_days * 86400.0)
            where.append("ts > ?")
            params.append(cutoff)

        params.append(limit)

        cursor = self._conn.execute(
            f"""
            SELECT id, role, content, embedding, ts FROM events
            WHERE {' AND '.join(where)}
            ORDER BY ts DESC, id DESC
            LIMIT ?
            """,
            params,
        )
        return list(cursor.fetchall())

    # FTS5 reserved tokens that would change query meaning if passed
    # through unchanged. Lowercased query tokens equal to these are
    # filtered out (a user saying "tell me about and" loses the "and"
    # token but keeps the rest — better than the query failing).
    _FTS5_RESERVED = frozenset({"and", "or", "not", "near"})

    def _fts5_search(
        self,
        query: str,
        limit: int,
        kinds: Optional[Tuple[str, ...]] = None,
        max_age_days: Optional[float] = None,
    ) -> List[Tuple[int, str, str]]:
        """Top-N rows by FTS5 BM25 ranking. Returns ``(id, role, content)``.

        Tokenises the query down to alphanumeric (+ hyphen) words, drops
        FTS5 operator words (``AND`` / ``OR`` / ``NOT`` / ``NEAR``) and
        joins by whitespace — FTS5's default ``MATCH`` semantics are
        AND across terms, which is the right default for "what was that
        thing about cargo" against a content corpus.

        Returns ``[]`` when the cleaned query has no tokens, or when the
        FTS5 query parser raises (degraded gracefully — caller sees the
        BM25 column as empty and dense-only RRF still returns).
        """

        assert self._conn is not None

        # Tokenize defensively. FTS5 special chars (`"`, `*`, `(`, `)`,
        # `:`, `-` at start, etc.) would otherwise change query meaning
        # or break parsing.
        raw_tokens = query.lower().split()
        tokens: List[str] = []
        for tok in raw_tokens:
            clean = "".join(c for c in tok if c.isalnum() or c == "-")
            clean = clean.strip("-")  # leading/trailing dash also FTS5-special
            if clean and clean not in self._FTS5_RESERVED:
                tokens.append(clean)
        if not tokens:
            return []
        fts_query = " ".join(tokens)

        where: List[str] = ["events_fts MATCH ?"]
        params: List[Any] = [fts_query]

        if kinds is None:
            where.append("events.role IN ('user', 'assistant')")
        else:
            placeholders = ",".join("?" * len(kinds))
            where.append(f"events.kind IN ({placeholders})")
            params.extend(kinds)

        if max_age_days is not None:
            cutoff = datetime.now(timezone.utc).timestamp() - (max_age_days * 86400.0)
            where.append("events.ts > ?")
            params.append(cutoff)

        where.append("events.content IS NOT NULL")
        where.append("events.content != ''")

        params.append(limit)

        try:
            cursor = self._conn.execute(
                f"""
                SELECT events.id, events.role, events.content
                FROM events_fts
                JOIN events ON events.id = events_fts.rowid
                WHERE {' AND '.join(where)}
                ORDER BY events_fts.rank
                LIMIT ?
                """,
                params,
            )
            return list(cursor.fetchall())
        except sqlite3.OperationalError as exc:
            # FTS5 query parse errors land here. Log + return [] so the
            # caller's RRF fuse falls back to dense-only.
            LOGGER.debug("🧬 FTS5 search failed: %s", exc)
            return []

    # --- Snapshot ----------------------------------------------------

    async def snapshot(self) -> Dict[str, Any]:
        if self._conn is None:
            return {"provider": self.name, "rows": 0}
        loop = asyncio.get_running_loop()
        async with self._lock:
            counts = await loop.run_in_executor(None, self._count_rows)
        return {
            "provider": self.name,
            "path": str(self._path),
            "rows": counts["total"],
            "embedded_rows": counts["embedded"],
            "embed_failures": self._embed_failures,
            "dim_mismatch_drops": self._dim_mismatch_drops,
            "embedder_model": self._embedder.model,
        }

    def _count_rows(self) -> Dict[str, int]:
        assert self._conn is not None
        total = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        embedded = self._conn.execute(
            "SELECT COUNT(*) FROM events WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        return {"total": int(total), "embedded": int(embedded)}


register_provider("memory", "sqlite_rag", SQLiteRAGMemoryStore)


_: Optional[MemoryStore] = None  # type: ignore[assignment]


__all__ = ["SQLiteRAGMemoryStore"]
