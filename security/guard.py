"""Capability guard for isolated workers (v0.7).

The guard is installed *inside the worker process* after the trusted runtime is
loaded. It uses Python's audit hooks to deny filesystem, process, network,
native-library and dynamic-import capabilities. It is a containment layer, not
a kernel sandbox: a hostile native extension could in principle bypass Python
audit hooks, which is why the worker also runs in a separate process with a
timeout, a temporary working directory and a minimal environment.
"""

from __future__ import annotations

from typing import Iterable, Optional, Set

__all__ = ["SecurityViolation", "install_guard", "ALLOWED_IMPORTS"]


class SecurityViolation(RuntimeError):
    """Raised when an isolated worker attempts a forbidden capability."""


# Modules that may be imported *after* the guard is active. The trusted runtime
# imports everything else before installation.
ALLOWED_IMPORTS: Set[str] = {
    "abc",
    "ast",
    "collections",
    "copy",
    "dataclasses",
    "enum",
    "functools",
    "json",
    "math",
    "random",
    "re",
    "typing",
}

_BLOCKED_PREFIXES = (
    # process creation / control (v0.8.1: fork and signals were previously allowed)
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",  # also matches os.forkpty
    "os.kill",  # also matches os.killpg
    "os.startfile",
    "os.setuid",
    "os.setgid",
    "os.setreuid",
    "os.setregid",
    "signal.",
    "pty.",
    "multiprocessing.",
    # filesystem
    "os.remove",
    "os.rename",
    "os.mkdir",
    "os.rmdir",
    "os.listdir",
    "os.scandir",
    "os.walk",
    "os.fwalk",
    "os.chdir",
    "os.chroot",
    "os.chmod",
    "os.chown",
    "os.chflags",
    "os.truncate",
    "os.utime",
    "os.mkfifo",
    "os.mknod",
    "os.symlink",
    "os.link",
    "os.putenv",
    "os.unsetenv",
    "shutil.",
    "pathlib.",
    "tempfile.",
    "glob.",
    "sqlite3.",
    "mmap.",
    # network / native / platform
    "subprocess.",
    "socket.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "webbrowser.",
    "ctypes.",
    "winreg.",
    "msvcrt.",
    "fcntl.",
)

_BLOCKED_EVENTS = {"open", "exec", "compile"}


def install_guard(allowed_imports: Optional[Iterable[str]] = None) -> None:
    allowed = set(ALLOWED_IMPORTS)
    if allowed_imports is not None:
        allowed = set(allowed_imports)

    def hook(event: str, args) -> None:
        if event in _BLOCKED_EVENTS:
            raise SecurityViolation("blocked capability: %s" % event)
        if event == "import":
            name = str(args[0]).split(".")[0] if args else ""
            if name not in allowed:
                raise SecurityViolation("blocked import: %s" % name)
            return
        for prefix in _BLOCKED_PREFIXES:
            if event.startswith(prefix):
                raise SecurityViolation("blocked capability: %s" % event)

    import sys

    sys.addaudithook(hook)
