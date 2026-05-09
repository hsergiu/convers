"""Memory & graph contracts — see `MODULARIZATION_PLAN.md` §3.5, §3.6."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, runtime_checkable

from voice_agent.contracts.types import ConversationEvent, Message


# --- Graph types -------------------------------------------------------------

EntityId = str


@dataclass
class Entity:
    id: EntityId
    kind: str  # "Person" | "Topic" | "Project" | "Preference" | "Persona" | …
    name: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    src: EntityId
    kind: str
    dst: EntityId
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SubGraph:
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)


# --- Protocols ---------------------------------------------------------------

@runtime_checkable
class MemoryStore(Protocol):
    """Conversation memory (working / episodic / semantic).

    ``recent(budget_tokens)`` is documented as a *token* budget for forward
    compatibility, but the v1 builtins (``in_memory``, ``sqlite``) treat the
    parameter as **approximate characters** because they don't ship a
    tokenizer. Plan §3.5 flagged this as a known v1 compromise. Token-aware
    backends should either honour the contract precisely (tokenize) or
    document their interpretation in their own module docstring — never
    silently inflate by ~4× without the caller knowing.
    """

    name: str

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    async def append(self, evt: ConversationEvent) -> None: ...

    async def recent(self, budget_tokens: int) -> List[Message]: ...

    async def search(self, query: str, k: int = 8) -> List[Message]: ...

    async def snapshot(self) -> Dict[str, Any]: ...


@runtime_checkable
class GraphStore(Protocol):
    """Long-term entity / relation graph (Kùzu / Memgraph / …)."""

    name: str

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    async def upsert_entity(self, ent: Entity) -> EntityId: ...

    async def upsert_relation(self, rel: Relation) -> None: ...

    async def neighborhood(
        self,
        entity_query: str,
        depth: int = 2,
        limit: int = 50,
    ) -> SubGraph: ...

    async def render_for_prompt(self, sub: SubGraph) -> str: ...


__all__ = [
    "Entity",
    "EntityId",
    "Relation",
    "SubGraph",
    "MemoryStore",
    "GraphStore",
]
