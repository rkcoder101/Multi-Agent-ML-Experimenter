"""Environment self-check (``experimentlab doctor``).

Every check returns a CheckResult. Statuses:
  PASS  requirement met            WARN  works, but worth attention
  FAIL  requirement not met        INFO  informational, never fails the run
  SKIP  check deliberately not run
The command exits non-zero only if a check FAILs. Ollama is optional in scripted mode.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from experimentlab.config import AppConfig, is_loopback_host

Status = Literal["PASS", "WARN", "FAIL", "INFO", "SKIP"]

REQUIRED_PACKAGES = ("numpy", "pandas", "pydantic")
SUPPORTED_PYTHON = ((3, 11), (3, 12))
DISK_WARN_BYTES = 2 * 1024**3
DISK_FAIL_BYTES = 200 * 1024**2
OLLAMA_PROBE_TIMEOUT = 2.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Returning None makes urllib raise HTTPError instead of following a 3xx."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback_opener() -> urllib.request.OpenerDirector:
    # ProxyHandler({}) ignores http_proxy/HTTPS_PROXY env vars, so loopback traffic is never
    # routed through a proxy; _RefuseRedirects replaces the default redirect handler.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirects())


def probe_ollama(base_url: str, timeout: float = OLLAMA_PROBE_TIMEOUT) -> tuple[bool, str]:
    """GET <base_url>/api/version on loopback only. Returns (reachable, detail)."""
    host = urlsplit(base_url).hostname
    if not is_loopback_host(host):  # defence in depth; config validation also enforces this
        return False, f"refused: {host!r} is not a loopback host"
    try:
        with _loopback_opener().open(f"{base_url}/api/version", timeout=timeout) as resp:
            body = json.loads(resp.read(4096).decode("utf-8"))
            return True, f"version {body.get('version', 'unknown')}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code} (redirects are not followed)"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return False, f"not reachable ({reason})"


def check_python() -> CheckResult:
    v = sys.version_info
    ok = (v.major, v.minor) in SUPPORTED_PYTHON
    return CheckResult(
        "python",
        "PASS" if ok else "FAIL",
        f"{v.major}.{v.minor}.{v.micro} (supported: 3.11, 3.12)",
    )


def check_venv() -> CheckResult:
    in_venv = sys.prefix != sys.base_prefix
    return CheckResult(
        "virtualenv",
        "PASS" if in_venv else "WARN",
        sys.prefix if in_venv else "not running inside a virtual environment",
    )


def check_packages() -> CheckResult:
    found, missing = [], []
    for name in REQUIRED_PACKAGES:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        return CheckResult("packages", "FAIL", "missing: " + ", ".join(missing))
    return CheckResult("packages", "PASS", ", ".join(found))


def _nearest_existing(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def check_runs_dir(runs_dir: Path) -> CheckResult:
    target = _nearest_existing(runs_dir)
    writable = os.access(target, os.W_OK)
    where = str(runs_dir) if target == runs_dir.resolve() else f"{runs_dir} (via {target})"
    return CheckResult("runs_dir", "PASS" if writable else "FAIL", f"writable: {where}")


def check_disk(runs_dir: Path) -> CheckResult:
    free = shutil.disk_usage(_nearest_existing(runs_dir)).free
    status: Status = "PASS"
    if free < DISK_FAIL_BYTES:
        status = "FAIL"
    elif free < DISK_WARN_BYTES:
        status = "WARN"
    return CheckResult("disk", status, f"{free / 1024**3:.1f} GiB free")


def check_memory() -> CheckResult:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            info = dict(line.split(":", 1) for line in fh if ":" in line)
        total = int(info["MemTotal"].split()[0]) / 1024**2
        avail = int(info["MemAvailable"].split()[0]) / 1024**2
        return CheckResult("memory", "INFO", f"{avail:.1f} GiB available of {total:.1f} GiB")
    except (OSError, KeyError, ValueError):
        return CheckResult("memory", "INFO", "unknown on this platform")


def check_ollama(config: AppConfig, enabled: bool = True) -> CheckResult:
    local = config.mode == "local"
    if not enabled:
        status: Status = "WARN" if local else "SKIP"
        return CheckResult("ollama", status, "probe disabled (--no-ollama)")
    reachable, detail = probe_ollama(config.ollama.base_url)
    where = f"{config.ollama.base_url}: {detail}"
    if local:
        return CheckResult("ollama", "PASS" if reachable else "FAIL", where)
    suffix = "not used in scripted mode" if reachable else "optional in scripted mode"
    return CheckResult("ollama", "INFO", f"{where}; {suffix}")


def run_doctor(config: AppConfig, probe_ollama_enabled: bool = True) -> list[CheckResult]:
    return [
        check_python(),
        check_venv(),
        check_packages(),
        CheckResult("config", "PASS", f"valid; mode={config.mode}, seed={config.seed}"),
        check_runs_dir(config.runs_dir),
        check_disk(config.runs_dir),
        check_memory(),
        check_ollama(config, enabled=probe_ollama_enabled),
    ]


def format_results(results: list[CheckResult], as_json: bool = False) -> str:
    if as_json:
        return json.dumps([asdict(r) for r in results], indent=2)
    width = max(len(r.name) for r in results)
    lines = [f"[{r.status:<4}] {r.name:<{width}}  {r.detail}" for r in results]
    failed = sum(r.status == "FAIL" for r in results)
    lines.append(f"doctor: {'FAILED' if failed else 'OK'} ({failed} failing check(s))")
    return "\n".join(lines)
