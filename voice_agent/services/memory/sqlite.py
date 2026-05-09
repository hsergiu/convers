"""SQLite + FTS5 MemoryStore.

The recommended persistent default per `MODULARIZATION_PLAN.md` §3.5: a
single SQLite file holds the full transcript (episodic memory) plus an FTS5
virtual table for keyword recall (semantic-lite — embeddings land in a
separate provider in Phase 4 alongside the graph work).

Stdlib ``sqlite3`` only — no extra dependencies. Heavy I/O happens on the
default executor so the asyncio loop never blocks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from voice_agent.contracts.memory import MemoryStore
from voice_agent.contracts.types import ConversationEvent, Message
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL NOT NULL,
    kind    TEXT NOT NULL,
    role    TEXT,
    content TEXT,
    payload TEXT NOT NULL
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


class SQLiteMemoryStore:
    """Persistent ``MemoryStore`` backed by SQLite + FTS5."""

    name = "sqlite"

    def __init__(self) -> None:
        self._path: Optional[Path] = None
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = asyncio.Lock()
        self._max_chars: int = 4000

    async def setup(self, cfg: Dict[str, Any]) -> None:
        raw_path = cfg.get("path") or "./voice_agent_memory.db"
        self._path = Path(raw_path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_chars = int(cfg.get("max_chars", 4000))

        loop = asyncio.get_running_loop()
        self._conn = await loop.run_in_executor(None, self._open_conn)
        LOGGER.info("🧠 SQLiteMemoryStore ready (path=%s)", self._path)

    def _open_conn(self) -> sqlite3.Connection:
        # ``check_same_thread=False`` is required because we drive the
        # connection from the executor thread *and* from the asyncio loop's
        # ``run_in_executor`` worker pool (any thread, not just one). The
        # ``_lock`` serialises access from the async layer.
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.executescript(_SCHEMA)
        conn.commit()
        return conn

    async def teardown(self) -> None:
        if self._conn is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._conn.close)
            self._conn = None

    async def append(self, evt: ConversationEvent) -> None:
        if self._conn is None:
            raise RuntimeError("SQLiteMemoryStore.setup() was not awaited")

        role = evt.payload.get("role") or (
            evt.kind if evt.kind in ("user", "assistant", "system") else None
        )
        content = evt.payload.get("text") or evt.payload.get("content") or ""
        ts = (
            evt.timestamp.timestamp()
            if evt.timestamp
            else datetime.now(timezone.utc).timestamp()
        )
        payload = json.dumps(evt.payload, default=str)

        loop = asyncio.get_running_loop()
        async with self._lock:
            await loop.run_in_executor(
                None,
                self._insert,
                ts,
                evt.kind,
                role,
                content,
                payload,
            )

    def _insert(
        self,
        ts: float,
        kind: str,
        role: Optional[str],
        content: str,
        payload: str,
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            "INSERT INTO events (ts, kind, role, content, payload) VALUES (?, ?, ?, ?, ?)",
            (ts, kind, role, content, payload),
        )
        self._conn.commit()

    async def recent(self, budget_tokens: int) -> List[Message]:
        if self._conn is None:
            raise RuntimeError("SQLiteMemoryStore.setup() was not awaited")

        # Pull the *newest* superset (ORDER BY DESC LIMIT), then trim to
        # char-budget client-side. ASC + LIMIT would silently drop new
        # history once the table grew past the limit, which is the bug
        # the Phase-2 reviewer caught.
        loop = asyncio.get_running_loop()
        async with self._lock:
            newest_first: List[Tuple[str, str]] = await loop.run_in_executor(
                None,
                self._fetch_recent,
                max(2 * budget_tokens // 50, 100),  # ~50 chars/row average
            )

        out: List[Message] = []
        used = 0
        for role, content in newest_first:
            cost = len(content)
            if out and used + cost > budget_tokens:
                break
            out.append(Message(role=role, content=content))
            used += cost
        out.reverse()  # restore chronological order for the LLM prompt
        return out

    def _fetch_recent(self, limit: int) -> List[Tuple[str, str]]:
        assert self._conn is not None
        cursor = self._conn.execute(
            """
            SELECT role, content FROM events
            WHERE role IN ('user','assistant','system') AND content IS NOT NULL AND content != ''
            ORDER BY ts DESC
            LIMIT ?
            """,
            (limit,),
        )
        return list(cursor.fetchall())

    async def search(self, query: str, k: int = 8) -> List[Message]:
        if self._conn is None or not query.strip():
            return []

        loop = asyncio.get_running_loop()
        async with self._lock:
            rows: List[Tuple[str, str]] = await loop.run_in_executor(
                None, self._fts_search, query, k
            )
        return [Message(role=role, content=content) for role, content in rows]

    def _fts_search(self, query: str, k: int) -> List[Tuple[str, str]]:
        assert self._conn is not None
        try:
            cursor = self._conn.execute(
                """
                SELECT e.role, e.content
                FROM events_fts f
                JOIN events e ON f.rowid = e.id
                WHERE events_fts MATCH ?
                ORDER BY e.ts DESC
                LIMIT ?
                """,
                (query, k),
            )
            return list(cursor.fetchall())
        except sqlite3.OperationalError as exc:
            # FTS5 rejects unbalanced quotes / bare operators. Quote the
            # query and retry once before giving up.
            LOGGER.debug("FTS search rejected raw query (%s); retrying quoted", exc)
            quoted = '"' + query.replace('"', '""') + '"'
            try:
                cursor = self._conn.execute(
                    """
                    SELECT e.role, e.content
                    FROM events_fts f
                    JOIN events e ON f.rowid = e.id
                    WHERE events_fts MATCH ?
                    ORDER BY e.ts DESC
                    LIMIT ?
                    """,
                    (quoted, k),
                )
                return list(cursor.fetchall())
            except sqlite3.OperationalError:
                return []

    async def snapshot(self) -> Dict[str, Any]:
        if self._conn is None:
            return {"provider": self.name, "rows": 0}
        loop = asyncio.get_running_loop()
        async with self._lock:
            rows = await loop.run_in_executor(None, self._count)
        return {"provider": self.name, "path": str(self._path), "rows": rows}

    def _count(self) -> int:
        assert self._conn is not None
        cur = self._conn.execute("SELECT COUNT(*) FROM events")
        return int(cur.fetchone()[0])


register_provider("memory", "sqlite", SQLiteMemoryStore)


_: Optional[MemoryStore] = None  # type: ignore[assignment]


__all__ = ["SQLiteMemoryStore"]
