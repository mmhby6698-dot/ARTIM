import json
import os
import tempfile


class Persistence:
    @staticmethod
    def save_state(filepath, state_dict):
        """Write ``state_dict`` as JSON atomically (temp file + ``os.replace``).

        A crash or full disk in the middle of a save can never leave a truncated
        file behind: the previous file stays intact until the new one is complete.
        """
        temporary = None
        try:
            directory = os.path.dirname(os.path.abspath(filepath))
            os.makedirs(directory, exist_ok=True)
            handle_fd, temporary = tempfile.mkstemp(
                prefix=os.path.basename(filepath) + ".", suffix=".tmp", dir=directory
            )
            with os.fdopen(handle_fd, "w", encoding="utf-8") as f:
                json.dump(state_dict, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, filepath)
            temporary = None
            return True
        except Exception as e:
            print(f"Error saving state: {e}")
            return False
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass

    @staticmethod
    def load_state(filepath):
        if not os.path.exists(filepath):
            return None
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading state: {e}")
            return None
