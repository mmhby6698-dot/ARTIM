"""Independent, on-disk architecture library (v0.2 requirement 11).

Each organism architecture can be saved as its own JSON file, independently of
any world snapshot, and loaded back into any compatible organism.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from cognition.contract import ArchitectureError, CognitiveArchitecture
from core.paths import resolve_path
from cognition.registry import architecture_from_dict

__all__ = ["ArchitectureLibrary"]

_INVALID = re.compile(r"[^0-9A-Za-z_\-\u0600-\u06FF]+")


class ArchitectureLibrary:
    def __init__(self, directory: str = "architectures") -> None:
        self.directory = resolve_path(directory or "architectures")

    # ------------------------------------------------------------------ names
    def _safe_name(self, name: str) -> str:
        safe = _INVALID.sub("_", str(name or "").strip()).strip("_")
        if not safe:
            raise ArchitectureError("architecture name is empty")
        return safe[:80]

    def path_for(self, name: str) -> str:
        return os.path.join(self.directory, self._safe_name(name) + ".json")

    # ------------------------------------------------------------------- io
    def save(self, name: str, architecture: CognitiveArchitecture, metadata: Optional[Dict[str, Any]] = None) -> str:
        os.makedirs(self.directory, exist_ok=True)
        path = self.path_for(name)
        payload = {
            "schema": 1,
            "name": self._safe_name(name),
            "saved_at": time.time(),
            "metadata": metadata or {},
            "architecture": architecture.to_dict(),
        }
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
        return path

    def load(self, name: str) -> CognitiveArchitecture:
        path = self.path_for(name)
        if not os.path.exists(path):
            raise ArchitectureError("architecture %r not found" % name)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ArchitectureError("cannot read architecture %r: %s" % (name, exc)) from exc
        return architecture_from_dict(payload.get("architecture") or {})

    def entries(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not os.path.isdir(self.directory):
            return results
        for filename in sorted(os.listdir(self.directory)):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(self.directory, filename)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError):
                continue
            architecture = payload.get("architecture") or {}
            results.append(
                {
                    "name": payload.get("name") or filename[:-5],
                    "arch_type": architecture.get("arch_type", "graph"),
                    "saved_at": payload.get("saved_at"),
                    "metadata": payload.get("metadata") or {},
                    "path": path,
                }
            )
        return results
