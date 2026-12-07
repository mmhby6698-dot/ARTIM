import copy
from collections import OrderedDict, deque

DEFAULT_DEAD_ARCHIVE_LIMIT = 500
DEFAULT_SNAPSHOT_LIMIT = 50


class BoundedIdSet:
    """A set of ids that remembers at most ``limit`` entries (oldest are dropped).

    Used by the engine to avoid archiving the same organism twice without
    letting the set grow for as long as the world runs.
    """

    def __init__(self, limit=5000):
        self.limit = max(1, int(limit))
        self._items = OrderedDict()

    def add(self, item):
        self._items.pop(item, None)
        self._items[item] = True
        while len(self._items) > self.limit:
            self._items.popitem(last=False)

    def discard(self, item):
        self._items.pop(item, None)

    def clear(self):
        self._items.clear()

    def __contains__(self, item):
        return item in self._items

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)


class HistoryManager:
    def __init__(self, dead_limit=DEFAULT_DEAD_ARCHIVE_LIMIT, snapshot_limit=DEFAULT_SNAPSHOT_LIMIT):
        self.snapshot_limit = max(1, int(snapshot_limit))
        self.snapshots = []  # list of state dicts (bounded)
        # Recent dead organisms only; the full record goes to the on-disk archive.
        self.dead_archive = deque(maxlen=max(1, int(dead_limit)))

    def push_snapshot(self, state_dict):
        # Deep copy to maintain exact version branch
        self.snapshots.append(copy.deepcopy(state_dict))
        if len(self.snapshots) > self.snapshot_limit:
            self.snapshots.pop(0)

    def archive_organism(self, organism_dict):
        self.dead_archive.append(organism_dict)

    def get_snapshot(self, index):
        if 0 <= index < len(self.snapshots):
            return self.snapshots[index]
        return None
