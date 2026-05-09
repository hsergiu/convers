"""No-op GraphStore — used when graph memory is disabled.

Mirrors the ``NullRecorder`` pattern from Phase 2: satisfies the Protocol
so the orchestrator never has to branch on whether the graph layer is
configured. ``neighborhood`` always returns an empty subgraph; rendering
returns the empty string.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from voice_agent.contracts.memory import (
    Entity,
    EntityId,
    GraphStore,
    Relation,
    SubGraph,
)
from voice_agent.registry import register_provider


class NullGraphStore:
    name = "null"

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return None

    async def teardown(self) -> None:
        return None

    async def upsert_entity(self, ent: Entity) -> EntityId:
        return ent.id or ""

    async def upsert_relation(self, rel: Relation) -> None:
        return None

    async def neighborhood(
        self,
        entity_query: str,
        depth: int = 2,
        limit: int = 50,
    ) -> SubGraph:
        return SubGraph()

    async def render_for_prompt(self, sub: SubGraph) -> str:
        return ""


register_provider("graph", "null", NullGraphStore)


_: Optional[GraphStore] = None  # type: ignore[assignment]


__all__ = ["NullGraphStore"]
