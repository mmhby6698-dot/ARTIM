"""Per-organism architecture version history (v0.2 requirement 12).

Every architecture change is recorded as a full, independent snapshot, so an
organism can return to a previous architecture. This is *history of a single
organism's cognition*; the world-wide archive is handled by
``storage.history``.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional

from cognition.contract import ArchitectureError, CognitiveArchitecture

__all__ = ["ArchitectureHistory"]


class ArchitectureHistory:
    def __init__(self, limit: int = 8) -> None:
        self.limit = max(1, int(limit))
        self.entries: List[Dict[str, Any]] = []
        self.next_version = 1

    def record(
        self,
        architecture: CognitiveArchitecture,
        reason: str = "mutation",
        generation: int = 0,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        version = self.next_version
        self.next_version += 1
        self.entries.append(
            {
                "version": version,
                "arch_type": architecture.arch_type,
                "reason": str(reason),
                "generation": int(generation),
                "events": copy.deepcopy(list(events or [])),
                "created_at": time.time(),
                "snapshot": architecture.to_dict(),
            }
        )
        while len(self.entries) > self.limit:
            self.entries.pop(0)
        return version

    def versions(self) -> List[Dict[str, Any]]:
        return [
            {
                "version": entry["version"],
                "arch_type": entry["arch_type"],
                "reason": entry["reason"],
                "generation": entry["generation"],
                "created_at": entry["created_at"],
            }
            for entry in self.entries
        ]

    def snapshot(self, version: int) -> Optional[Dict[str, Any]]:
        for entry in self.entries:
            if int(entry["version"]) == int(version):
                return copy.deepcopy(entry["snapshot"])
        return None

    def latest(self) -> Optional[Dict[str, Any]]:
        if not self.entries:
            return None
        return copy.deepcopy(self.entries[-1]["snapshot"])

    def revert(self, version: int, limits=None) -> CognitiveArchitecture:
        """Rebuild the architecture that was stored at ``version``."""
        from cognition.registry import architecture_from_dict

        snapshot = self.snapshot(version)
        if snapshot is None:
            raise ArchitectureError("architecture version %s does not exist" % version)
        return architecture_from_dict(snapshot, limits=limits)

    def __len__(self) -> int:
        return len(self.entries)

    def to_dict(self) -> Dict[str, Any]:
        return {"limit": self.limit, "next_version": self.next_version, "entries": self.entries}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ArchitectureHistory":
        history = cls(limit=(data or {}).get("limit", 8))
        data = data or {}
        entries = data.get("entries") or []
        if isinstance(entries, list):
            history.entries = [entry for entry in entries if isinstance(entry, dict) and "snapshot" in entry]
        try:
            history.next_version = max(1, int(data.get("next_version", len(history.entries) + 1)))
        except (TypeError, ValueError):
            history.next_version = len(history.entries) + 1
        return history
