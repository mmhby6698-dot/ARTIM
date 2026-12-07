"""Append-only durable archive (v0.3).

Removal from the active population is not historical destruction. Dead
organisms, extinct species and genealogy events are appended to JSONL files on
disk. The in-memory lists are bounded; the archive is not (until the operator
chooses to move it), so historical records remain recoverable.

Writes are buffered and flushed by record count and on explicit ``flush``
(done on save and on engine shutdown) to keep the 2GB/cheap-disk target.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from core.paths import resolve_path

__all__ = ["ArchiveStore"]

_KIND = re.compile(r"[^a-z0-9_]+")


class ArchiveStore:
    def __init__(self, directory: str = "archive", enabled: bool = True, flush_threshold: int = 20) -> None:
        self.directory = resolve_path(directory or "archive")
        self.enabled = bool(enabled)
        self.flush_threshold = max(1, int(flush_threshold))
        self._buffers: Dict[str, List[Dict[str, Any]]] = {}
        self.last_error: Optional[str] = None

    def _kind(self, kind: str) -> str:
        cleaned = _KIND.sub("_", str(kind or "events").lower()).strip("_")
        return cleaned or "events"

    def _path(self, kind: str) -> str:
        return os.path.join(self.directory, self._kind(kind) + ".jsonl")

    def append(self, kind: str, record: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        if not isinstance(record, dict):
            return False
        payload = dict(record)
        payload.setdefault("archived_at", time.time())
        self._buffers.setdefault(self._kind(kind), []).append(payload)
        if len(self._buffers[self._kind(kind)]) >= self.flush_threshold:
            return self.flush()
        return True

    def flush(self) -> bool:
        if not self.enabled:
            return False
        try:
            os.makedirs(self.directory, exist_ok=True)
            for kind, records in list(self._buffers.items()):
                if not records:
                    continue
                with open(self._path(kind), "a", encoding="utf-8") as handle:
                    for record in records:
                        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                self._buffers[kind] = []
            return True
        except OSError as exc:
            self.last_error = str(exc)
            return False

    def read(self, kind: str, limit: int = 100) -> List[Dict[str, Any]]:
        self.flush()
        path = self._path(kind)
        if not os.path.exists(path):
            return []
        records: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        continue
        except OSError as exc:
            self.last_error = str(exc)
            return []
        if limit is not None and limit > 0:
            return records[-int(limit):]
        return records

    def count(self, kind: str) -> int:
        return len(self.read(kind, limit=0))

    def close(self) -> None:
        self.flush()
