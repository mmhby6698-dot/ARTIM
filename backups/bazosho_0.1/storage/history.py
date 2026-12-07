import copy

class HistoryManager:
    def __init__(self):
        self.snapshots = [] # list of state dicts
        self.dead_archive = [] # list of dead organisms archives

    def push_snapshot(self, state_dict):
        # Deep copy to maintain exact version branch
        self.snapshots.append(copy.deepcopy(state_dict))
        if len(self.snapshots) > 50: # limit snapshots
            self.snapshots.pop(0)

    def archive_organism(self, organism_dict):
        self.dead_archive.append(organism_dict)

    def get_snapshot(self, index):
        if 0 <= index < len(self.snapshots):
            return self.snapshots[index]
        return None
