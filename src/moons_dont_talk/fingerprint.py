"""Fingerprints: what the receipt binds to.

Data files are hashed in chunks (never slurped). The config is hashed in
canonical JSON. Code is the git HEAD plus a hash of the working-tree diff
when dirty, or a hash of the training script when there is no git. The
environment is the sorted list of installed distributions.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

CHUNK_BYTES = 1024 * 1024
GIT_TIMEOUT_S = 15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint_data(paths: list[Optional[Path]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in paths:
        if p is None:
            continue
        key = str(p)
        if not p.exists():
            out[key] = {"sha256": None, "bytes": None, "missing": True}
            continue
        out[key] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "missing": False}
    return out


def fingerprint_config(raw: dict[str, Any]) -> str:
    return sha256_text(canonical_json(raw))


def _git(args: list[str], cwd: Path) -> Optional[str]:
    try:
        res = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def fingerprint_code(base_dir: Path, script: Optional[Path]) -> dict[str, Any]:
    head = _git(["rev-parse", "HEAD"], base_dir)
    if head is not None:
        status = _git(["status", "--porcelain"], base_dir) or ""
        dirty = bool(status.strip())
        diff_hash = None
        if dirty:
            diff = _git(["diff", "HEAD"], base_dir) or ""
            untracked = [ln[3:] for ln in status.splitlines() if ln.startswith("??")]
            diff_hash = sha256_text(diff + "\n" + "\n".join(sorted(untracked)))
        return {"kind": "git", "head": head.strip(), "dirty": dirty, "diff_sha256": diff_hash}
    if script is not None and script.exists():
        return {"kind": "script", "path": str(script), "sha256": sha256_file(script)}
    return {"kind": "none"}


def fingerprint_env() -> dict[str, Any]:
    try:
        from importlib.metadata import distributions

        dists = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata and d.metadata.get("Name")})
    except Exception:  # pragma: no cover - metadata access is best effort
        dists = []
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "distributions_sha256": sha256_text("\n".join(dists)) if dists else None,
        "distribution_count": len(dists),
    }


#: How many characters of a digest identify a dataset in the UI. Short enough to
#: read out, long enough that two datasets in one workspace will not collide.
SNAPSHOT_ID_CHARS = 12


def dataset_snapshot(cfg: Any, findings: list[Any]) -> dict[str, Any]:
    """Describe the training data as it was for this run.

    `fingerprints.data` already proves which bytes were used. This is the same
    data said in the terms two runs get compared in: an id, a row count, a size.
    Rows come from the check that counted them, so a run whose data was never
    read reports None rather than a number nobody measured.
    """
    train = cfg.resolve(cfg.data.train)
    val = cfg.resolve(cfg.data.val)
    prints = fingerprint_data([train, val])
    train_print = prints.get(str(train), {}) if train else {}

    rows: Optional[int] = None
    valid: Optional[int] = None
    for f in findings:
        d = f.to_dict() if hasattr(f, "to_dict") else f
        if d.get("check_id") == "data-train-present":
            ev = d.get("evidence") or {}
            rows = ev.get("rows") if isinstance(ev.get("rows"), int) else None
            valid = ev.get("valid") if isinstance(ev.get("valid"), int) else None
            break

    digest = train_print.get("sha256")
    return {
        "id": ("ds_" + digest[:SNAPSHOT_ID_CHARS]) if digest else None,
        "path": str(train) if train else None,
        "sha256": digest,
        "bytes": train_print.get("bytes"),
        "rows": rows,
        "valid_rows": valid,
        "val_path": str(val) if val else None,
    }
