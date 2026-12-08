"""Champion store (v0.10): the best species ("گونهٔ برتر"), saved to disk.

A champion is one organism's genome (its cognitive architecture) plus the
metadata needed to restart from it: species signature, fitness (the v0.9 score:
lifetime food energy + offspring bonus), tick, generation, era, mutation rate
and the species colour.

Files live in ``<project root>/champions/`` (configurable with ``champions_dir``)
and are written atomically (temp file + ``os.replace``, via
:class:`storage.persistence.Persistence`). ``active.json`` records which saved
champion is the "active seed" used for rebirth after a total extinction.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

from core.paths import resolve_path
from storage.persistence import Persistence

__all__ = ["ChampionStore"]

_INVALID = re.compile(r"[^0-9A-Za-z_\-\u0600-\u06FF]+")
_ACTIVE = "active.json"
SCHEMA = 1


class ChampionStore:
    def __init__(self, directory: str = "champions") -> None:
        self.directory = resolve_path(directory or "champions")

    # ------------------------------------------------------------------ names
    def path_for(self, name: str) -> str:
        safe = _INVALID.sub("_", str(name or "").strip()).strip("_")
        if not safe or safe == os.path.splitext(_ACTIVE)[0]:
            safe = "champion"
        return os.path.join(self.directory, safe[:80] + ".json")

    @staticmethod
    def default_name(champion: Dict[str, Any]) -> str:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        species = str(champion.get("species") or "species").replace(":", "-")
        return "champion_%s_%s" % (stamp, species)

    # ------------------------------------------------------------------ write
    def save(self, champion: Dict[str, Any], name: Optional[str] = None) -> Optional[str]:
        payload = dict(champion)
        payload.setdefault("schema", SCHEMA)
        payload.setdefault("saved_at", time.time())
        path = self.path_for(name or self.default_name(champion))
        return path if Persistence.save_state(path, payload) else None

    def set_active(self, champion: Dict[str, Any], path: Optional[str] = None) -> Optional[str]:
        active_path = os.path.join(self.directory, _ACTIVE)
        payload = {
            "schema": SCHEMA,
            "file": os.path.basename(path) if path else None,
            "champion": dict(champion),
        }
        return active_path if Persistence.save_state(active_path, payload) else None

    # ------------------------------------------------------------------- read
    def load(self, path: str) -> Optional[Dict[str, Any]]:
        if not os.path.isabs(path):
            path = os.path.join(self.directory, path)
        data = Persistence.load_state(path)
        if not isinstance(data, dict):
            return None
        if "champion" in data and "architecture" not in data:  # active.json wrapper
            data = data.get("champion")
        if not isinstance(data, dict) or not isinstance(data.get("architecture"), dict):
            return None
        return data

    def load_active(self) -> Optional[Dict[str, Any]]:
        path = os.path.join(self.directory, _ACTIVE)
        if not os.path.exists(path):
            return None
        return self.load(path)

    def list(self) -> List[Dict[str, Any]]:
        """Saved champions, newest first: ``{"file", "path", "champion"}``."""
        if not os.path.isdir(self.directory):
            return []
        items = []
        for filename in os.listdir(self.directory):
            if not filename.endswith(".json") or filename == _ACTIVE:
                continue
            path = os.path.join(self.directory, filename)
            champion = self.load(path)
            if champion is not None:
                items.append({"file": filename, "path": path, "champion": champion})
        items.sort(key=lambda item: float(item["champion"].get("saved_at") or 0.0), reverse=True)
        return items
