"""SQLite-backed GraphStore.

The pragmatic v1 of the §3.6 graph layer — a real graph store without the
operational overhead of Kùzu / Memgraph / Neo4j. Two tables (entities +
relations) plus a couple of indexes get us:

* O(log n) entity lookup by name (case-insensitive).
* 1-to-N-hop neighborhood traversal via iterative SQL joins.
* Timestamped ``first_seen`` / ``last_seen`` so "as of last week" queries
  remain possible (per §3.6 ingestion guidance).

This isn't a substitute for Kùzu when we eventually want Cypher-shaped
queries — but it's the right v1 default because every deployment already
has SQLite and the conversation graph stays small (~10⁴ entities).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from voice_agent.contracts.memory import (
    Entity,
    EntityId,
    GraphStore,
    Relation,
    SubGraph,
)
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    name        TEXT NOT NULL,
    properties  TEXT NOT NULL DEFAULT '{}',
    first_seen  REAL NOT NULL,
    last_seen   REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind);

CREATE TABLE IF NOT EXISTS relations (
    src_id      TEXT NOT NULL,
    kind        TEXT NOT NULL,
    dst_id      TEXT NOT NULL,
    properties  TEXT NOT NULL DEFAULT '{}',
    since       REAL NOT NULL,
    last_seen   REAL NOT NULL,
    PRIMARY KEY (src_id, kind, dst_id)
);

CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(src_id);
CREATE INDEX IF NOT EXISTS idx_relations_dst ON relations(dst_id);
"""


_NAME_TOKEN = re.compile(r"[\w\-']+", re.UNICODE)


def _entity_id(name: str, kind: str) -> str:
    return f"{kind.lower()}:{name.strip().lower()}"


class SQLiteGraphStore:
    """``GraphStore`` over stdlib SQLite. No external deps."""

    name = "sqlite"

    def __init__(self) -> None:
        self._conn: Optional[sqlite3.Connection] = None
        self._path: Optional[Path] = None
        self._lock = asyncio.Lock()

    async def setup(self, cfg: Dict[str, Any]) -> None:
        raw_path = cfg.get("path") or "./voice_agent_graph.db"
        self._path = Path(raw_path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_running_loop()
        self._conn = await loop.run_in_executor(None, self._open_conn)
        LOGGER.info("🕸️ SQLiteGraphStore ready (path=%s)", self._path)

    def _open_conn(self) -> sqlite3.Connection:
        # ``check_same_thread=False`` matches the SQLite memory store; the
        # async ``_lock`` serialises access from the asyncio side.
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.executescript(_SCHEMA)
        conn.commit()
        return conn

    async def teardown(self) -> None:
        if self._conn is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._conn.close)
            self._conn = None

    # --- Mutations -------------------------------------------------------

    async def upsert_entity(self, ent: Entity) -> EntityId:
        if self._conn is None:
            raise RuntimeError("SQLiteGraphStore.setup() was not awaited")
        ent_id = ent.id or _entity_id(ent.name, ent.kind)
        ts = time.time()
        loop = asyncio.get_running_loop()
        async with self._lock:
            await loop.run_in_executor(
                None,
                self._upsert_entity_sync,
                ent_id,
                ent.kind,
                ent.name,
                json.dumps(ent.properties or {}, default=str),
                ts,
            )
        return ent_id

    def _upsert_entity_sync(
        self,
        ent_id: str,
        kind: str,
        name: str,
        properties_json: str,
        ts: float,
    ) -> None:
        assert self._conn is not None
        # Insert with last_seen=ts; on conflict, update name/properties and
        # advance last_seen but keep first_seen.
        self._conn.execute(
            """
            INSERT INTO entities (id, kind, name, properties, first_seen, last_seen)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kind       = excluded.kind,
                name       = excluded.name,
                properties = excluded.properties,
                last_seen  = excluded.last_seen
            """,
            (ent_id, kind, name, properties_json, ts, ts),
        )
        self._conn.commit()

    async def upsert_relation(self, rel: Relation) -> None:
        if self._conn is None:
            raise RuntimeError("SQLiteGraphStore.setup() was not awaited")
        ts = time.time()
        loop = asyncio.get_running_loop()
        async with self._lock:
            await loop.run_in_executor(
                None,
                self._upsert_relation_sync,
                rel.src,
                rel.kind,
                rel.dst,
                json.dumps(rel.properties or {}, default=str),
                ts,
            )

    def _upsert_relation_sync(
        self,
        src: str,
        kind: str,
        dst: str,
        properties_json: str,
        ts: float,
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO relations (src_id, kind, dst_id, properties, since, last_seen)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(src_id, kind, dst_id) DO UPDATE SET
                properties = excluded.properties,
                last_seen  = excluded.last_seen
            """,
            (src, kind, dst, properties_json, ts, ts),
        )
        self._conn.commit()

    # --- Retrieval -------------------------------------------------------

    async def neighborhood(
        self,
        entity_query: str,
        depth: int = 2,
        limit: int = 50,
    ) -> SubGraph:
        if self._conn is None:
            raise RuntimeError("SQLiteGraphStore.setup() was not awaited")

        tokens = [tok.lower() for tok in _NAME_TOKEN.findall(entity_query) if len(tok) > 2]
        if not tokens:
            return SubGraph()

        loop = asyncio.get_running_loop()
        async with self._lock:
            entities, relations = await loop.run_in_executor(
                None,
                self._neighborhood_sync,
                tokens,
                depth,
                limit,
            )
        return SubGraph(entities=entities, relations=relations)

    def _neighborhood_sync(
        self,
        tokens: List[str],
        depth: int,
        limit: int,
    ) -> Tuple[List[Entity], List[Relation]]:
        assert self._conn is not None
        # Seed: any entity whose name (case-insensitive) contains one of the
        # tokens. ``LIKE`` is intentionally cheap; for v1 conversation
        # graphs (small) the table scan is not a hotspot.
        seed_ids: Set[str] = set()
        like_clause = " OR ".join(["LOWER(name) LIKE ?"] * len(tokens))
        params = [f"%{tok}%" for tok in tokens]
        rows = self._conn.execute(
            f"SELECT id FROM entities WHERE {like_clause} ORDER BY last_seen DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        seed_ids.update(row[0] for row in rows)

        # BFS to ``depth`` hops.
        frontier = set(seed_ids)
        all_ids = set(seed_ids)
        all_relations: List[Relation] = []
        for _ in range(max(0, depth)):
            if not frontier:
                break
            placeholders = ",".join("?" for _ in frontier)
            rel_rows = self._conn.execute(
                f"""
                SELECT src_id, kind, dst_id, properties, since, last_seen
                FROM relations
                WHERE src_id IN ({placeholders}) OR dst_id IN ({placeholders})
                """,
                tuple(frontier) * 2,
            ).fetchall()

            new_ids = set()
            for src, kind, dst, props_json, since, last_seen in rel_rows:
                rel = Relation(
                    src=src,
                    kind=kind,
                    dst=dst,
                    properties=_safe_json(props_json),
                )
                # Track timestamps as side data — Relation dataclass has
                # ``properties`` so we stash these there.
                rel.properties.setdefault("_since", since)
                rel.properties.setdefault("_last_seen", last_seen)
                all_relations.append(rel)
                if src not in all_ids:
                    new_ids.add(src)
                if dst not in all_ids:
                    new_ids.add(dst)
            all_ids |= new_ids
            frontier = new_ids

        if not all_ids:
            return [], []

        placeholders = ",".join("?" for _ in all_ids)
        ent_rows = self._conn.execute(
            f"SELECT id, kind, name, properties FROM entities WHERE id IN ({placeholders})",
            tuple(all_ids),
        ).fetchall()
        entities = [
            Entity(id=eid, kind=kind, name=name, properties=_safe_json(props))
            for eid, kind, name, props in ent_rows
        ]
        # Cap relations to ``limit`` — keep the most recently active ones.
        all_relations.sort(
            key=lambda r: r.properties.get("_last_seen", 0.0), reverse=True
        )
        return entities, all_relations[:limit]

    async def render_for_prompt(self, sub: SubGraph) -> str:
        if not sub.entities and not sub.relations:
            return ""

        ent_by_id = {e.id: e for e in sub.entities}
        lines: List[str] = []
        for rel in sub.relations:
            src = ent_by_id.get(rel.src)
            dst = ent_by_id.get(rel.dst)
            if src and dst:
                lines.append(f"- {src.name} {rel.kind.replace('_', ' ')} {dst.name}.")
            # Drop dangling endpoints rather than leaking the raw
            # ``kind:name`` id (which the LLM would happily quote back).

        # Add solo-entity context for any seed match without relations.
        for ent in sub.entities:
            has_rel = any(
                r.src == ent.id or r.dst == ent.id for r in sub.relations
            )
            if not has_rel:
                lines.append(f"- {ent.name} ({ent.kind}).")

        # Cap render length so it doesn't blow the LLM context budget.
        if not lines:
            return ""
        return "Known facts:\n" + "\n".join(lines[:32])


def _safe_json(text: Optional[str]) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


register_provider("graph", "sqlite", SQLiteGraphStore)


_: Optional[GraphStore] = None  # type: ignore[assignment]


__all__ = ["SQLiteGraphStore"]
