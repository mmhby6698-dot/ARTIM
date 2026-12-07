"""Isolated worker process (v0.7).

Protocol: one JSON job on stdin, one JSON result on stdout.

Commands:
  decide  - load an architecture from data, observe sensors, decide
  probe   - attempt a forbidden capability and report whether the guard blocked it
  sleep   - sleep for a duration (used to test the parent timeout)
  crash   - raise immediately (used to test crash containment)
"""

from __future__ import annotations

import ctypes
import importlib
import json
import os
import socket
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Trusted runtime is imported BEFORE the guard is installed.
from security.guard import SecurityViolation, install_guard  # noqa: E402


def _probe(kind: str) -> dict:
    if kind == "open":
        with open(os.path.join(PROJECT_ROOT, "config.json"), "r", encoding="utf-8") as handle:
            handle.read(16)
        return {"blocked": False}
    if kind == "os":
        os.system("echo isolated-probe")
        return {"blocked": False}
    if kind == "subprocess":
        subprocess.run(["cmd", "/c", "echo isolated-probe"], capture_output=True)
        return {"blocked": False}
    if kind == "socket":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect(("127.0.0.1", 9))
        finally:
            sock.close()
        return {"blocked": False}
    if kind == "ctypes":
        ctypes.CDLL("kernel32.dll" if sys.platform == "win32" else "libc.so.6")
        return {"blocked": False}
    if kind == "import":
        importlib.import_module("ftplib")
        return {"blocked": False}
    if kind == "cwd":
        return {"blocked": False, "cwd": os.getcwd(), "root": PROJECT_ROOT}
    return {"blocked": False, "unknown": kind}


def _decide(job: dict) -> dict:
    from cognition.contract import Action  # noqa: F401 - ensures module is loaded
    from cognition.registry import architecture_from_dict

    architecture = architecture_from_dict(job.get("architecture") or {})
    install_guard()
    sensors = {str(key): float(value) for key, value in (job.get("sensors") or {}).items()}
    steps = max(1, int(job.get("steps", 1)))
    action = None
    for _ in range(steps):
        architecture.observe(sensors)
        action = architecture.decide()
    assert action is not None
    return {
        "action": list(action.move),
        "rest": bool(action.rest),
        "arch_type": architecture.arch_type,
        "components": architecture.component_count(),
    }


def dispatch(job: dict) -> dict:
    command = str(job.get("command", "decide"))
    if command == "probe":
        install_guard()
        return _probe(str(job.get("probe", "open")))
    if command == "sleep":
        time.sleep(max(0.0, float(job.get("seconds", 5.0))))
        return {"slept": True}
    if command == "crash":
        raise RuntimeError("intentional worker crash")
    if command == "decide":
        return _decide(job)
    raise ValueError("unknown worker command %r" % command)


def main() -> None:
    try:
        raw = sys.stdin.read()
        job = json.loads(raw or "{}")
        payload = {"ok": True, "result": dispatch(job)}
    except SecurityViolation as exc:
        payload = {"ok": False, "blocked": True, "error": "SecurityViolation: %s" % exc}
    except BaseException as exc:  # noqa: BLE001 - report every worker failure to the parent
        payload = {"ok": False, "blocked": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
