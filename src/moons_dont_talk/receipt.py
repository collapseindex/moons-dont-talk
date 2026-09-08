"""Receipts: the paperwork that says what was checked, against what.

A receipt binds a verdict to fingerprints of the data, config, code, and
environment. `verify` recomputes the fingerprints and reports drift:

    VALID     everything the receipt binds to is unchanged
    STALE     only the Python environment changed (soft drift)
    INVALID   data, config, or code changed (the verdict no longer applies)
    TAMPERED  the receipt's own hash does not match its body
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import ENGINE_NAME, __version__
from .config import ConfigError, JobConfig, load_config
from .findings import Finding, coverage, verdict
from .fingerprint import canonical_json, fingerprint_code, fingerprint_config, fingerprint_data, fingerprint_env, sha256_text

RECEIPT_PREFIX = "mdt_"
RECEIPT_ID_HEX = 6
RECEIPT_SCHEMA = 1

VALID = "VALID"
STALE = "STALE"
INVALID = "INVALID"
TAMPERED = "TAMPERED"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_receipt(
    cfg: JobConfig,
    findings: list[Finding],
    canary_summary: Optional[dict[str, Any]],
    economics: Optional[dict[str, Any]],
    script: Optional[Path],
    kind: str = "gate",
    dataset_snapshot: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    # Everything that belongs to a receipt goes in before the hash is taken.
    # Adding a field afterwards makes the receipt disagree with its own digest,
    # which is what D-007 was.
    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "kind": kind,
        "engine": {"name": ENGINE_NAME, "version": __version__},
        "created_at": _now_iso(),
        "config_path": str(cfg.path) if cfg.path else None,
        # Where this run sits in a model's history. Declared in the config, so
        # an absent parent means nobody said, not that mdt failed to work it out.
        "lineage": {
            "parent": cfg.lineage.parent or None,
            "family": cfg.lineage.family or None,
            "version": cfg.lineage.version or None,
            "purpose": cfg.lineage.purpose or None,
            "note": cfg.lineage.note or None,
        },
        # What the training data was, in the terms a person compares runs in.
        # The fingerprint below proves identity; this describes it.
        "dataset_snapshot": dataset_snapshot,
        "verdict": verdict(findings),
        "coverage": coverage(findings),
        "fingerprints": {
            "data": fingerprint_data([cfg.resolve(cfg.data.train), cfg.resolve(cfg.data.val)]),
            "config_sha256": fingerprint_config(cfg.raw),
            "code": fingerprint_code(cfg.base_dir, script),
            "env": fingerprint_env(),
            "model": {"name": cfg.model.name, "revision": cfg.model.revision, "tokenizer_revision": cfg.model.tokenizer_revision},
        },
        "config_snapshot": cfg.raw,
        "checks": [f.to_dict() for f in findings],
        "canary": canary_summary,
        "economics": economics,
    }
    digest = sha256_text(canonical_json(body))
    body["receipt_sha256"] = digest
    body["receipt_id"] = RECEIPT_PREFIX + digest[:RECEIPT_ID_HEX]
    return body


def write_receipt(receipt: dict[str, Any], stamp: str, work_root: Path) -> Path:
    work_root.mkdir(parents=True, exist_ok=True)
    path = work_root / f"{stamp}_receipt_{receipt['receipt_id']}.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: obj}


def config_diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    a, b = _flatten(old), _flatten(new)
    lines = []
    for key in sorted(set(a) | set(b)):
        if key not in a:
            lines.append(f"{key}: (absent) -> {b[key]!r}")
        elif key not in b:
            lines.append(f"{key}: {a[key]!r} -> (absent)")
        elif a[key] != b[key]:
            lines.append(f"{key}: {a[key]!r} -> {b[key]!r}")
    return lines


@dataclass
class VerifyResult:
    status: str
    reasons: list[str] = field(default_factory=list)
    receipt: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": self.reasons,
            "receipt_id": (self.receipt or {}).get("receipt_id"),
            "verdict": (self.receipt or {}).get("verdict"),
            "created_at": (self.receipt or {}).get("created_at"),
        }


def verify_receipt(path: str | Path) -> VerifyResult:
    p = Path(path)
    try:
        receipt = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return VerifyResult(INVALID, [f"cannot read receipt: {exc}"])
    if not isinstance(receipt, dict) or "receipt_sha256" not in receipt:
        return VerifyResult(INVALID, ["not a receipt: missing receipt_sha256"])

    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "receipt_id")}
    digest = sha256_text(canonical_json(body))
    if digest != receipt.get("receipt_sha256") or receipt.get("receipt_id") != RECEIPT_PREFIX + digest[:RECEIPT_ID_HEX]:
        return VerifyResult(TAMPERED, ["receipt body does not match its hash"], receipt)

    hard: list[str] = []
    soft: list[str] = []
    fps = receipt.get("fingerprints", {})

    cfg: Optional[JobConfig] = None
    cfg_path = receipt.get("config_path")
    if cfg_path and Path(cfg_path).exists():
        try:
            cfg = load_config(cfg_path)
        except ConfigError as exc:
            hard.append(f"config no longer loads: {exc}")
    else:
        hard.append(f"config file missing: {cfg_path}")

    if cfg is not None:
        if fingerprint_config(cfg.raw) != fps.get("config_sha256"):
            diff = config_diff(receipt.get("config_snapshot", {}), cfg.raw)
            hard.append("config changed: " + ("; ".join(diff[:10]) if diff else "(hash differs)"))
        current_data = fingerprint_data([cfg.resolve(cfg.data.train), cfg.resolve(cfg.data.val)])
        for key, old in fps.get("data", {}).items():
            new = current_data.get(key)
            if new is None:
                hard.append(f"data file no longer referenced by config: {key}")
            elif new.get("sha256") != old.get("sha256"):
                hard.append(f"data changed: {key} ({old.get('bytes')} -> {new.get('bytes')} bytes)")
        for key in current_data:
            if key not in fps.get("data", {}):
                hard.append(f"new data file not covered by receipt: {key}")

        script = None
        try:
            from .canary import training_script

            script = training_script(cfg)
        except Exception:  # pragma: no cover
            script = None
        code_now = fingerprint_code(cfg.base_dir, script)
        code_old = fps.get("code", {})
        if code_now != code_old:
            hard.append(f"code changed: {_code_desc(code_old)} -> {_code_desc(code_now)}")

    env_now = fingerprint_env()
    env_old = fps.get("env", {})
    if env_now.get("distributions_sha256") != env_old.get("distributions_sha256") or env_now.get("python") != env_old.get("python"):
        soft.append(f"python environment changed ({env_old.get('python')} / {env_old.get('distribution_count')} dists -> {env_now.get('python')} / {env_now.get('distribution_count')} dists)")

    if hard:
        return VerifyResult(INVALID, hard + soft, receipt)
    if soft:
        return VerifyResult(STALE, soft, receipt)
    return VerifyResult(VALID, [], receipt)


def _code_desc(fp: dict[str, Any]) -> str:
    kind = fp.get("kind")
    if kind == "git":
        return f"git {str(fp.get('head'))[:10]}{' dirty' if fp.get('dirty') else ''}"
    if kind == "script":
        return f"script {str(fp.get('sha256'))[:10]}"
    return "no code fingerprint"
