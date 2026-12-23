"""Artifact bundle: atomic writes, manifest with SHA-256 hashes, integrity checks, and the
only path from which a model file may ever be loaded.

Atomicity: files are written into a fresh hidden directory ``runs/<id>/.artifacts.tmp-*``,
each file is fsynced, then the directory is renamed to ``runs/<id>/artifacts`` in one
``os.rename`` (atomic on the same filesystem). A crash leaves either no ``artifacts``
directory or a complete one; leftover temporary directories are removed on the next
finalization attempt. The run database stores the manifest hash, so a bundle that does not
match its database record is never trusted.

Trust: ``trusted_model_path`` accepts only a validated run id. The path is built by the
application (never taken from a user), must not be a symlink, must sit inside the run's
own directory, and the file's hash must match the manifest *and* the database. Pickle-based
formats execute code when loaded, so nothing else is ever loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from pathlib import Path

ARTIFACT_DIR = "artifacts"
MODEL_FILE = "model.joblib"
MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = "experimentlab-artifacts-v1"


class ArtifactError(RuntimeError):
    """A bundle is missing, partial, tampered with or not from this run."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platforms without directory fds
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cleanup_partials(run_dir: Path) -> list[str]:
    """Remove temporary bundle directories left by an interrupted export (ours only)."""
    removed = []
    for p in run_dir.glob(".artifacts.tmp-*"):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
            removed.append(p.name)
    return removed


def stage_bundle(run_dir: Path, files: dict[str, bytes], run_id: str) -> tuple[Path, dict]:
    """Write files plus manifest.json into a temporary directory. Returns (dir, manifest)."""
    tmp = run_dir / f".artifacts.tmp-{secrets.token_hex(6)}"
    tmp.mkdir()
    entries = {}
    for name, data in sorted(files.items()):
        if "/" in name or name.startswith("."):
            raise ArtifactError(f"invalid artifact name {name!r}")
        path = tmp / name
        with open(path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        entries[name] = {"sha256": sha256_bytes(data), "bytes": len(data)}
    manifest = {"format": FORMAT_VERSION, "run_id": run_id, "files": entries}
    data = json_bytes(manifest)
    with open(tmp / MANIFEST_FILE, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    _fsync_dir(tmp)
    return tmp, manifest


def publish_bundle(run_dir: Path, tmp: Path) -> Path:
    final = run_dir / ARTIFACT_DIR
    if final.exists():
        raise ArtifactError(f"{final} already exists; refusing to overwrite a bundle")
    os.rename(tmp, final)
    _fsync_dir(run_dir)
    return final


def manifest_sha(manifest: dict) -> str:
    return sha256_bytes(json_bytes(manifest))


def verify_bundle(run_dir: Path, expected_manifest_sha: str | None) -> dict:
    """Check every file against the manifest and the manifest against the database."""
    final = run_dir / ARTIFACT_DIR
    problems: list[str] = []
    if not final.is_dir() or final.is_symlink():
        return {"ok": False, "problems": ["artifact directory missing"], "files": {}}
    try:
        manifest = json.loads((final / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "problems": [f"manifest unreadable: {exc}"], "files": {}}
    if expected_manifest_sha and manifest_sha(manifest) != expected_manifest_sha:
        problems.append("manifest does not match the run database record")
    files = {}
    for name, meta in manifest.get("files", {}).items():
        path = final / name
        if path.is_symlink() or not path.is_file():
            problems.append(f"{name}: missing")
            continue
        actual = sha256_file(path)
        ok = actual == meta["sha256"]
        files[name] = {"bytes": path.stat().st_size, "sha256": actual, "ok": ok}
        if not ok:
            problems.append(f"{name}: hash mismatch")
    extra = sorted(
        p.name for p in final.iterdir() if p.name not in files and p.name != MANIFEST_FILE
    )
    if extra:
        problems.append(f"unexpected files: {extra}")
    return {"ok": not problems, "problems": problems, "files": files, "manifest": manifest}


def trusted_model_path(run_dir: Path, expected_model_sha: str, expected_manifest_sha: str) -> Path:
    """The model file of a finalized run, after every integrity check. Raises ArtifactError."""
    run_dir = Path(run_dir)
    final = run_dir / ARTIFACT_DIR
    path = final / MODEL_FILE
    if final.is_symlink() or path.is_symlink():
        raise ArtifactError("artifact paths must not be symlinks")
    if path.resolve().parent != final.resolve() or final.resolve().parent != run_dir.resolve():
        raise ArtifactError("model file is outside the run's artifact directory")
    check = verify_bundle(run_dir, expected_manifest_sha)
    if not check["ok"]:
        raise ArtifactError("artifact bundle failed verification: " + "; ".join(check["problems"]))
    if check["files"].get(MODEL_FILE, {}).get("sha256") != expected_model_sha:
        raise ArtifactError("model file hash does not match the run database")
    return path
