"""Project-root relative path helpers.

Relative paths coming from ``config.json`` or from defaults (``config.json``,
``archive``, ``architectures``, ``multiverse_worlds``, ``save_state.json``) are
resolved against the project directory, not the current working directory, so
the app behaves the same no matter where it is started from. Absolute paths are
returned unchanged.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_path(path):
    if not path:
        return path
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)
