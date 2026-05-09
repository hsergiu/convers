"""``graph_query`` tool — surface the GraphStore neighborhood to the LLM.

Lets the LLM ask "what do I know about X?" and get back the same
linearized facts the prompt-injector would have shown automatically.
Useful when the LLM wants to disambiguate or verify before responding.
"""

from __future__ import annotations

from typing import Any, Dict

from voice_agent.contracts.memory import GraphStore
from voice_agent.contracts.tools import ToolHandler
from voice_agent.contracts.types import Tool


_SCHEMA = Tool(
    name="graph_query",
    description=(
        "Look up entities and relations in the agent's long-term graph "
        "memory. Returns natural-language facts about people, projects, "
        "preferences, and topics seen earlier in conversation."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Entity name or topic to look up.",
            },
            "depth": {
                "type": "integer",
                "description": "How many relation hops to traverse (default 2).",
                "default": 2,
            },
        },
        "required": ["query"],
    },
)


class GraphQueryTool:
    name = "graph_query"

    def __init__(self, graph: GraphStore) -> None:
        self.schema = _SCHEMA
        self._graph = graph

    async def call(self, arguments: Dict[str, Any]) -> Any:
        query = (arguments or {}).get("query", "").strip()
        if not query:
            return {"error": "missing required 'query' argument"}
        depth = int(arguments.get("depth", 2) or 2)

        sub = await self._graph.neighborhood(query, depth=depth, limit=50)
        rendered = await self._graph.render_for_prompt(sub)
        return {
            "query": query,
            "facts": rendered or "(no entities matched)",
            "entity_count": len(sub.entities),
            "relation_count": len(sub.relations),
        }


__all__ = ["GraphQueryTool"]
