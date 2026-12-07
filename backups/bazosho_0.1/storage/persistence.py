import json
import os

class Persistence:
    @staticmethod
    def save_state(filepath, state_dict):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(state_dict, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"Error saving state: {e}")
            return False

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
