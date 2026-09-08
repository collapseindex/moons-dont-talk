"""The gate: plan, canary, checkpoint proof, economics, receipt. One call."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .canary import CanaryResult, run_canary, training_script
from .checks.memory import run_memory_checks
from .checks.config_checks import run_config_checks
from .checks.data import run_data_checks
from .checks.economics import run_economics_checks
from .checks.env import run_env_checks
from .config import JobConfig
from .findings import Finding, coverage, verdict
from .receipt import build_receipt, stamp_now, write_receipt


FALLBACK_WORK_DIRNAME = ".mdt"


def resolve_work_dir(cfg: JobConfig) -> tuple[Path, bool]:
    """The directory canary telemetry and receipts go to. Normally
    <output_dir>/mdt; if that cannot be created, <config dir>/.mdt, so a
    FAIL for an unwritable output dir still produces a receipt."""
    try:
        cfg.mdt_dir.mkdir(parents=True, exist_ok=True)
        return cfg.mdt_dir, False
    except OSError:
        fallback = cfg.base_dir / FALLBACK_WORK_DIRNAME
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback, True


def run_plan(cfg: JobConfig) -> list[Finding]:
    findings: list[Finding] = []
    findings.extend(run_data_checks(cfg))
    findings.extend(run_config_checks(cfg))
    findings.extend(run_env_checks(cfg))
    return findings


@dataclass
class GateResult:
    findings: list[Finding]
    canary: Optional[CanaryResult] = None
    economics: Optional[dict[str, Any]] = None
    receipt: Optional[dict[str, Any]] = None
    receipt_path: Optional[Path] = None
    stamp: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return verdict(self.findings)

    @property
    def coverage(self) -> dict[str, int]:
        return coverage(self.findings)

    def finding(self, check_id: str) -> Optional[Finding]:
        for f in self.findings:
            if f.check_id == check_id:
                return f
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "coverage": self.coverage,
            "checks": [f.to_dict() for f in self.findings],
            "canary": self.canary.summary() if self.canary else None,
            "economics": self.economics,
            "probe": self.extra.get("probe"),
            "receipt_id": (self.receipt or {}).get("receipt_id"),
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
        }


def run_gate(cfg: JobConfig, with_canary: bool = True, write: bool = True) -> GateResult:
    stamp = stamp_now()
    findings = run_plan(cfg)
    result = GateResult(findings=findings, stamp=stamp)
    work_dir, fell_back = resolve_work_dir(cfg)
    result.extra["work_dir"] = str(work_dir)
    result.extra["work_dir_fallback"] = fell_back
    if with_canary:
        # Measuring what fits launches the trainer, so it belongs to the full
        # gate. The quick pass promises to touch no accelerator and keeps it.
        memory_findings, search = run_memory_checks(cfg, work_dir / "probe")
        findings.extend(memory_findings)
        result.extra["probe"] = search.to_dict()

        canary = run_canary(cfg, stamp, work_dir)
        result.canary = canary
        findings.extend(canary.findings)
        if canary.phase_a is not None:
            econ_findings, projection = run_economics_checks(cfg, canary.phase_a)
            findings.extend(econ_findings)
            result.economics = projection
    if write:
        receipt = build_receipt(
            cfg,
            findings,
            result.canary.summary() if result.canary else None,
            result.economics,
            training_script(cfg),
        )
        result.receipt = receipt
        result.receipt_path = write_receipt(receipt, stamp, work_dir)
    return result
