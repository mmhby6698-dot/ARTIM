"""Process-level sandbox (v0.7, hardened in v0.8.1).

Each job runs in a fresh Python process with ``-I -S`` (isolated mode, no site
packages), a temporary working directory, a minimal environment, a hard timeout
and capped output (enforced while reading; the child is killed when the cap is
exceeded). On POSIX the worker also lowers its own rlimits (memory, CPU, file
size, process count). A crash or hang is contained in the child; the parent
keeps running and receives a structured failure.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

__all__ = ["SandboxResult", "SecuritySandbox"]

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
_IS_WINDOWS = sys.platform == "win32"
_CREATE_NO_WINDOW = 0x08000000


def _kill(process: "subprocess.Popen") -> None:
    try:
        process.kill()
    except OSError:
        pass


@dataclass
class SandboxResult:
    ok: bool
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    blocked: bool = False
    timed_out: bool = False
    returncode: Optional[int] = None
    duration_ms: float = 0.0
    stderr: str = ""

    def __bool__(self) -> bool:
        return self.ok


class SecuritySandbox:
    def __init__(self, timeout: float = 2.0, max_output: int = 200_000, memory_mb: Optional[int] = 512) -> None:
        self.timeout = max(0.1, float(timeout))
        self.max_output = max(1024, int(max_output))
        self.memory_mb = int(memory_mb) if memory_mb else None

    def _environment(self, workdir: str) -> Dict[str, str]:
        keep = ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "PATHEXT")
        env = {key: os.environ[key] for key in keep if key in os.environ}
        env.update(
            {
                "HOME": workdir,
                "USERPROFILE": workdir,
                "TEMP": workdir,
                "TMP": workdir,
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        return env

    def _limits(self) -> Dict[str, Any]:
        """Resource limits sent to the worker (applied on POSIX only)."""
        limits: Dict[str, Any] = {
            "cpu_seconds": int(math.ceil(self.timeout)) + 1,
            "fsize_bytes": 0,
            "no_new_processes": True,
        }
        if self.memory_mb:
            limits["memory_mb"] = self.memory_mb
        return limits

    def run_job(self, job: Dict[str, Any]) -> SandboxResult:
        workdir = tempfile.mkdtemp(prefix="bazosho_iso_")
        started = time.perf_counter()
        command = [sys.executable, "-I", "-S", _WORKER]
        flags = _CREATE_NO_WINDOW if _IS_WINDOWS else 0
        payload_in = dict(job)
        payload_in.setdefault("limits", self._limits())
        try:
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=workdir,
                    env=self._environment(workdir),
                    creationflags=flags,
                )
            except OSError as exc:
                return SandboxResult(
                    ok=False,
                    error="worker could not start: %s" % exc,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                )
            outcome = self._supervise(process, json.dumps(payload_in, ensure_ascii=False))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        duration = (time.perf_counter() - started) * 1000.0
        if outcome["timed_out"]:
            return SandboxResult(
                ok=False,
                error="worker timed out after %.2fs" % self.timeout,
                timed_out=True,
                duration_ms=duration,
            )
        if outcome["exceeded"]:
            return SandboxResult(
                ok=False,
                error="worker output exceeded the limit",
                returncode=outcome["returncode"],
                duration_ms=duration,
            )
        returncode = outcome["returncode"]
        stdout = outcome["stdout"].decode("utf-8", errors="replace").strip()
        stderr = outcome["stderr"].decode("utf-8", errors="replace").strip()
        payload = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
        if not isinstance(payload, dict):
            return SandboxResult(
                ok=False,
                error="worker returned no JSON result (exit %s)" % returncode,
                returncode=returncode,
                duration_ms=duration,
                stderr=stderr[-2000:],
            )
        if not payload.get("ok"):
            return SandboxResult(
                ok=False,
                data=payload.get("result") or {},
                error=str(payload.get("error") or "worker failed"),
                blocked=bool(payload.get("blocked")),
                returncode=returncode,
                duration_ms=duration,
                stderr=stderr[-2000:],
            )
        return SandboxResult(
            ok=True,
            data=payload.get("result") or {},
            returncode=returncode,
            duration_ms=duration,
            stderr=stderr[-2000:],
        )

    def _supervise(self, process: "subprocess.Popen", stdin_text: str) -> Dict[str, Any]:
        """Feed the job, read stdout/stderr with a hard byte cap, enforce the timeout.

        The output cap is enforced *while reading*: as soon as the total number of
        bytes from stdout + stderr exceeds ``max_output`` the child is killed, so a
        hostile worker cannot make the parent buffer unbounded output.
        """
        buffers = {"stdout": bytearray(), "stderr": bytearray()}
        state = {"total": 0, "exceeded": False}
        lock = threading.Lock()

        def pump(name: str, stream) -> None:
            try:
                while True:
                    chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
                    if not chunk:
                        break
                    with lock:
                        state["total"] += len(chunk)
                        if state["total"] > self.max_output:
                            state["exceeded"] = True
                            over = True
                        else:
                            buffers[name].extend(chunk)
                            over = False
                    if over:
                        _kill(process)
                        break
            except (OSError, ValueError):
                pass

        def feed() -> None:
            try:
                process.stdin.write(stdin_text.encode("utf-8"))
                process.stdin.close()
            except (OSError, ValueError):
                pass

        threads = [
            threading.Thread(target=pump, args=("stdout", process.stdout), daemon=True),
            threading.Thread(target=pump, args=("stderr", process.stderr), daemon=True),
            threading.Thread(target=feed, daemon=True),
        ]
        for thread in threads:
            thread.start()
        timed_out = False
        try:
            process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill(process)
            process.wait()
        for thread in threads:
            thread.join(timeout=2.0)
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        return {
            "timed_out": timed_out and not state["exceeded"],
            "exceeded": state["exceeded"],
            "returncode": process.returncode,
            "stdout": bytes(buffers["stdout"]),
            "stderr": bytes(buffers["stderr"]),
        }

    def decide(self, architecture: Dict[str, Any], sensors: Dict[str, float], steps: int = 1) -> SandboxResult:
        return self.run_job(
            {
                "command": "decide",
                "architecture": architecture,
                "sensors": sensors,
                "steps": steps,
            }
        )

    def probe(self, kind: str) -> SandboxResult:
        return self.run_job({"command": "probe", "probe": str(kind)})
