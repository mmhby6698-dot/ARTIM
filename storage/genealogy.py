"""Genealogy tree (v0.3).

Every birth, method, mutation event, compatibility decision and pre-acceptance
evaluation is recorded per node. The in-memory tree is bounded; the append-only
archive on disk (``storage.archive``) keeps the full history.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional

__all__ = ["Genealogy"]


class Genealogy:
    def __init__(self, memory_limit: int = 20000) -> None:
        self.memory_limit = max(0, int(memory_limit))
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []
        self.dropped = 0

    # ------------------------------------------------------------------ writes
    def add_birth(
        self,
        organism: Any,
        tick: int = 0,
        parents: Optional[Iterable[str]] = None,
        method: str = "asexual",
        detail: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        identifier = getattr(organism, "id", None)
        if not identifier:
            return {}
        parent_ids = [str(parent) for parent in (parents or []) if parent]
        node = {
            "id": str(identifier),
            "parents": parent_ids,
            "generation": int(getattr(organism, "generation", 1) or 1),
            "born_tick": int(tick),
            "died_tick": None,
            "method": str(method),
            "arch_type": getattr(organism, "arch_type", "unknown"),
            "species": getattr(organism, "species_signature", None),
            "origin": dict(getattr(organism, "arch_origin", {}) or {}),
            "detail": dict(detail or {}),
            "created_at": time.time(),
        }
        self.nodes[str(identifier)] = node
        if str(identifier) not in self.order:
            self.order.append(str(identifier))
        self._enforce_limit()
        return node

    def record_death(self, organism_id: str, tick: int = 0, cause: str = "unknown") -> bool:
        node = self.nodes.get(str(organism_id))
        if node is None:
            return False
        node["died_tick"] = int(tick)
        node["cause"] = str(cause)
        return True

    def _enforce_limit(self) -> None:
        if self.memory_limit <= 0 or len(self.order) <= self.memory_limit:
            return
        excess = len(self.order) - self.memory_limit
        for identifier in self.order[:excess]:
            self.nodes.pop(identifier, None)
            self.dropped += 1
        self.order = self.order[excess:]

    # ----------------------------------------------------------------- queries
    def get(self, organism_id: str) -> Optional[Dict[str, Any]]:
        return self.nodes.get(str(organism_id))

    def ancestors(self, organism_id: str, max_depth: int = 50) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        seen = set()
        frontier = [str(organism_id)]
        depth = 0
        while frontier and depth <= max_depth:
            next_frontier = []
            for identifier in frontier:
                if identifier in seen:
                    continue
                seen.add(identifier)
                node = self.nodes.get(identifier)
                if node is None:
                    continue
                result.append(node)
                next_frontier.extend(node.get("parents") or [])
            frontier = next_frontier
            depth += 1
        return result

    def descendants(self, organism_id: str) -> List[Dict[str, Any]]:
        wanted = {str(organism_id)}
        changed = True
        while changed:
            changed = False
            for identifier, node in self.nodes.items():
                if identifier in wanted:
                    continue
                if any(parent in wanted for parent in node.get("parents") or []):
                    wanted.add(identifier)
                    changed = True
        return [self.nodes[identifier] for identifier in self.order if identifier in wanted and identifier != str(organism_id)]

    def tree(self, organism_id: str, depth: int = 3) -> Dict[str, Any]:
        node = self.nodes.get(str(organism_id))
        if node is None:
            return {}
        children = [
            child
            for child in self.nodes.values()
            if str(organism_id) in [str(parent) for parent in child.get("parents") or []]
        ]
        return {
            "node": node,
            "children": [self.tree(child["id"], depth - 1) for child in children if depth > 0],
        }

    def by_generation(self) -> Dict[int, List[Dict[str, Any]]]:
        generations: Dict[int, List[Dict[str, Any]]] = {}
        for node in self.nodes.values():
            generations.setdefault(int(node.get("generation", 0)), []).append(node)
        return generations

    def changes_since(self, tick: int) -> List[Dict[str, Any]]:
        return [
            node
            for node in self.nodes.values()
            if int(node.get("born_tick", 0)) >= int(tick) and node.get("detail")
        ]

    def stats(self) -> Dict[str, Any]:
        alive = [node for node in self.nodes.values() if node.get("died_tick") is None]
        generations = self.by_generation()
        return {
            "nodes": len(self.nodes),
            "alive": len(alive),
            "dropped_in_memory": self.dropped,
            "max_generation": max(generations) if generations else 0,
            "roots": sum(1 for node in self.nodes.values() if not node.get("parents")),
        }

    # ---------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {"memory_limit": self.memory_limit, "dropped": self.dropped, "nodes": self.nodes, "order": self.order}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Genealogy":
        data = data or {}
        genealogy = cls(memory_limit=data.get("memory_limit", 20000))
        nodes = data.get("nodes")
        if isinstance(nodes, dict):
            genealogy.nodes = {
                str(identifier): node
                for identifier, node in nodes.items()
                if isinstance(node, dict) and "generation" in node
            }
        order = data.get("order")
        genealogy.order = [str(item) for item in order] if isinstance(order, list) else list(genealogy.nodes)
        try:
            genealogy.dropped = int(data.get("dropped", 0))
        except (TypeError, ValueError):
            genealogy.dropped = 0
        return genealogy
