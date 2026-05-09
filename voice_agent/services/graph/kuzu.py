"""Kùzu-backed GraphStore (lazy import).

Per `MODULARIZATION_PLAN.md` §3.6 — Kùzu is the recommended embedded graph
DB once the Cypher-shaped query workload outgrows what SQLite delivers.
For v1 we ship the SQLite implementation as the default; this module
exists so a power-user can switch with one config line:

    "graph": {"provider": "kuzu", "path": "./graph.kz"}

Setup will fail at runtime if ``kuzu`` is not installed — the registry's
auto-import shows the failure as a WARN line so the LookupError later is
self-explanatory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from voice_agent.contracts.memory import (
    Entity,
    EntityId,
    GraphStore,
    Relation,
    SubGraph,
)
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


def _entity_id(name: str, kind: str) -> str:
    return f"{kind.lower()}:{name.strip().lower()}"


_SCHEMA_NODE = """
CREATE NODE TABLE IF NOT EXISTS Entity(
    id STRING PRIMARY KEY,
    kind STRING,
    name STRING,
    properties STRING,
    first_seen DOUBLE,
    last_seen DOUBLE
)
"""

_SCHEMA_REL = """
CREATE REL TABLE IF NOT EXISTS RELATED(
    FROM Entity TO Entity,
    kind STRING,
    properties STRING,
    since DOUBLE,
    last_seen DOUBLE
)
"""


class KuzuGraphStore:
    name = "kuzu"

    def __init__(self) -> None:
        self._db: Any = None
        self._conn: Any = None
        self._lock = asyncio.Lock()
        self._path: Optional[Path] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            import kuzu  # type: ignore
        except ImportError as exc:
            raise RuntimeError("kuzu is not installed (pip install kuzu)") from exc

        raw_path = cfg.get("path") or "./voice_agent_graph.kz"
        self._path = Path(raw_path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_running_loop()

        def _open() -> Tuple[Any, Any]:
            db = kuzu.Database(str(self._path))
            conn = kuzu.Connection(db)
            try:
                conn.execute(_SCHEMA_NODE)
            except Exception:  # pragma: no cover - already exists path
                pass
            try:
                conn.execute(_SCHEMA_REL)
            except Exception:  # pragma: no cover
                pass
            return db, conn

        self._db, self._conn = await loop.run_in_executor(None, _open)
        LOGGER.info("🕸️ KuzuGraphStore ready (path=%s)", self._path)

    async def teardown(self) -> None:
        # Kùzu's Python bindings close on garbage-collect; explicit close
        # exists on Connection in newer versions.
        if self._conn is not None and hasattr(self._conn, "close"):
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                LOGGER.debug("kuzu connection close failed", exc_info=True)
        self._conn = None
        self._db = None

    # --- Mutations -------------------------------------------------------

    async def upsert_entity(self, ent: Entity) -> EntityId:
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
        # MERGE = upsert in Cypher.
        cypher = """
        MERGE (e:Entity {id: $id})
        ON CREATE SET e.kind = $kind, e.name = $name,
                      e.properties = $props, e.first_seen = $ts, e.last_seen = $ts
        ON MATCH  SET e.kind = $kind, e.name = $name,
                      e.properties = $props, e.last_seen = $ts
        """
        self._conn.execute(
            cypher,
            {"id": ent_id, "kind": kind, "name": name, "props": properties_json, "ts": ts},
        )

    async def upsert_relation(self, rel: Relation) -> None:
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
        cypher = """
        MATCH (a:Entity {id: $src}), (b:Entity {id: $dst})
        MERGE (a)-[r:RELATED {kind: $kind}]->(b)
        ON CREATE SET r.properties = $props, r.since = $ts, r.last_seen = $ts
        ON MATCH  SET r.properties = $props, r.last_seen = $ts
        """
        self._conn.execute(
            cypher,
            {"src": src, "dst": dst, "kind": kind, "props": properties_json, "ts": ts},
        )

    # --- Retrieval -------------------------------------------------------

    async def neighborhood(
        self,
        entity_query: str,
        depth: int = 2,
        limit: int = 50,
    ) -> SubGraph:
        loop = asyncio.get_running_loop()
        async with self._lock:
            entities, relations = await loop.run_in_executor(
                None,
                self._neighborhood_sync,
                entity_query,
                max(1, depth),
                limit,
            )
        return SubGraph(entities=entities, relations=relations)

    def _neighborhood_sync(
        self,
        query: str,
        depth: int,
        limit: int,
    ) -> Tuple[List[Entity], List[Relation]]:
        # Use a parameterized variable-length pattern to walk depth hops.
        cypher = (
            "MATCH (seed:Entity) WHERE LOWER(seed.name) CONTAINS LOWER($query) "
            f"OPTIONAL MATCH (seed)-[r:RELATED*1..{depth}]-(other:Entity) "
            "RETURN seed, r, other LIMIT $limit"
        )
        result = self._conn.execute(cypher, {"query": query, "limit": limit})
        seen_entities: Dict[str, Entity] = {}
        relations: List[Relation] = []
        # The kuzu QueryResult API differs across versions; handle both
        # ``has_next/get_next`` and iterable forms.
        rows: List[Any] = []
        if hasattr(result, "has_next"):
            while result.has_next():
                rows.append(result.get_next())
        else:  # pragma: no cover
            try:
                rows = list(result)
            except Exception:
                rows = []

        for row in rows:
            seed_node = row[0] if len(row) > 0 else None
            rel_path = row[1] if len(row) > 1 else None
            other_node = row[2] if len(row) > 2 else None
            for node in (seed_node, other_node):
                if node is None:
                    continue
                ent = _node_to_entity(node)
                if ent is not None:
                    seen_entities[ent.id] = ent
            if rel_path is not None:
                relations.extend(_path_to_relations(rel_path))

        return list(seen_entities.values()), relations[:limit]

    async def render_for_prompt(self, sub: SubGraph) -> str:
        # Identical rendering to the SQLite store — the prompt format is
        # not backend-specific.
        if not sub.entities and not sub.relations:
            return ""
        ent_by_id = {e.id: e for e in sub.entities}
        lines: List[str] = []
        for rel in sub.relations:
            src = ent_by_id.get(rel.src)
            dst = ent_by_id.get(rel.dst)
            if src and dst:
                lines.append(f"- {src.name} {rel.kind.replace('_', ' ')} {dst.name}.")
        for ent in sub.entities:
            has_rel = any(r.src == ent.id or r.dst == ent.id for r in sub.relations)
            if not has_rel:
                lines.append(f"- {ent.name} ({ent.kind}).")
        if not lines:
            return ""
        return "Known facts:\n" + "\n".join(lines[:32])


def _node_to_entity(node: Any) -> Optional[Entity]:
    try:
        # Kùzu returns nodes as dicts with ``_label`` etc; the actual
        # property names live at the top level.
        if isinstance(node, dict):
            data = node
        else:
            data = dict(node) if hasattr(node, "__iter__") else {}
        if not data.get("id"):
            return None
        properties_raw = data.get("properties") or "{}"
        if isinstance(properties_raw, str):
            try:
                properties = json.loads(properties_raw)
            except json.JSONDecodeError:
                properties = {}
        else:
            properties = properties_raw if isinstance(properties_raw, dict) else {}
        return Entity(
            id=str(data["id"]),
            kind=str(data.get("kind") or "Entity"),
            name=str(data.get("name") or data["id"]),
            properties=properties,
        )
    except Exception:
        return None


def _path_to_relations(rel: Any) -> List[Relation]:
    # Kuzu's path objects expose `_rels` lists in some versions; in others
    # the relation comes back as a single dict. We try both.
    out: List[Relation] = []
    if isinstance(rel, list):
        for r in rel:
            parsed = _rel_dict_to_relation(r)
            if parsed:
                out.append(parsed)
        return out
    parsed = _rel_dict_to_relation(rel)
    if parsed:
        out.append(parsed)
    return out


def _rel_dict_to_relation(r: Any) -> Optional[Relation]:
    try:
        if hasattr(r, "_rels"):
            return _rel_dict_to_relation(r._rels[0]) if r._rels else None
        data = r if isinstance(r, dict) else dict(r)
    except Exception:
        return None

    src = data.get("_src") or data.get("src_id") or ""
    dst = data.get("_dst") or data.get("dst_id") or ""
    kind = data.get("kind") or "related"
    if not src or not dst:
        return None
    properties_raw = data.get("properties") or "{}"
    if isinstance(properties_raw, str):
        try:
            properties = json.loads(properties_raw)
        except json.JSONDecodeError:
            properties = {}
    else:
        properties = properties_raw if isinstance(properties_raw, dict) else {}
    return Relation(src=str(src), kind=str(kind), dst=str(dst), properties=properties)


register_provider("graph", "kuzu", KuzuGraphStore)


_: Optional[GraphStore] = None  # type: ignore[assignment]


__all__ = ["KuzuGraphStore"]
