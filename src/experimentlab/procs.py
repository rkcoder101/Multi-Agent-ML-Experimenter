"""Process identity for ownership records (run workers, finalization).

A bare PID can be reused by an unrelated process after a crash. On Linux the owner token
is ``pid:starttime`` (field 22 of ``/proc/<pid>/stat``), so a recycled PID does not look
like the original owner. Elsewhere it falls back to ``pid:0`` and a liveness probe.
"""

from __future__ import annotations

import os
from pathlib import Path


def _stat(pid: int) -> list[str]:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return []
    # the command name (field 2) may contain spaces; fields after the last ')' are fixed
    return stat.rsplit(")", 1)[-1].split()


def _start_time(pid: int) -> str:
    rest = _stat(pid)
    return rest[19] if len(rest) > 19 else "0"


def token_for(pid: int | None = None) -> str:
    pid = os.getpid() if pid is None else pid
    return f"{pid}:{_start_time(pid)}"


def token_alive(token: str | None) -> bool:
    """True if the process that wrote ``token`` is still the same running process."""
    if not token:
        return False
    try:
        pid_s, start = token.split(":", 1)
        pid = int(pid_s)
    except ValueError:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass  # exists but owned by another user
    except OSError:
        return False
    if Path("/proc").is_dir():
        rest = _stat(pid)
        if rest and rest[0] in ("Z", "X"):  # exited, not yet reaped: not a live owner
            return False
        if start != "0":
            return _start_time(pid) == start
    return True
