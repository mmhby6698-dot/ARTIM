"""Process-level sandbox (v0.7).

Each job runs in a fresh Python process with ``-I -S`` (isolated mode, no site
packages), a temporary working directory, a minimal environment, a hard timeout
and capped output. A crash or hang is contained in the child; the parent keeps
running and receives a structured failure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

__all__ = ["SandboxResult", "SecuritySandbox"]

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
_IS_WINDOWS = sys.platform == "win32"
_CREATE_NO_WINDOW = 0x08000000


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
    def __init__(self, timeout: float = 2.0, max_output: int = 200_000) -> None:
        self.timeout = max(0.1, float(timeout))
        self.max_output = max(1024, int(max_output))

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

    def run_job(self, job: Dict[str, Any]) -> SandboxResult:
        workdir = tempfile.mkdtemp(prefix="bazosho_iso_")
        started = time.perf_counter()
        command = [sys.executable, "-I", "-S", _WORKER]
        flags = _CREATE_NO_WINDOW if _IS_WINDOWS else 0
        try:
            completed = subprocess.run(
                command,
                input=json.dumps(job, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                cwd=workdir,
                env=self._environment(workdir),
                creationflags=flags,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False,
                error="worker timed out after %.2fs" % self.timeout,
                timed_out=True,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                error="worker could not start: %s" % exc,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        duration = (time.perf_counter() - started) * 1000.0
        stdout = (completed.stdout or "").strip()
        stderr = (completed.stderr or "").strip()
        if len(stdout) > self.max_output or len(stderr) > self.max_output:
            return SandboxResult(
                ok=False,
                error="worker output exceeded the limit",
                returncode=completed.returncode,
                duration_ms=duration,
            )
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
                error="worker returned no JSON result (exit %s)" % completed.returncode,
                returncode=completed.returncode,
                duration_ms=duration,
                stderr=stderr[-2000:],
            )
        if not payload.get("ok"):
            return SandboxResult(
                ok=False,
                data=payload.get("result") or {},
                error=str(payload.get("error") or "worker failed"),
                blocked=bool(payload.get("blocked")),
                returncode=completed.returncode,
                duration_ms=duration,
                stderr=stderr[-2000:],
            )
        return SandboxResult(
            ok=True,
            data=payload.get("result") or {},
            returncode=completed.returncode,
            duration_ms=duration,
            stderr=stderr[-2000:],
        )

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
