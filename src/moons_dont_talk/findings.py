"""Findings, statuses, and coverage accounting.

Every check produces exactly one Finding. A check that could not run says
so with NA (does not apply to this job) or UNAVAILABLE (applies, but the
evidence is missing), and both are counted in coverage. Silence is not a
pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
NA = "NA"
UNAVAILABLE = "UNAVAILABLE"

STATUSES = (PASS, WARN, FAIL, NA, UNAVAILABLE)

VERDICT_PASS = "PASS"
VERDICT_WARN = "WARN"
VERDICT_FAIL = "FAIL"

PHASE_PLAN = "plan"
PHASE_CANARY = "canary"
PHASE_MEMORY = "memory"
PHASE_CHECKPOINT = "checkpoint"
PHASE_ECONOMICS = "economics"


@dataclass
class Finding:
    check_id: str
    status: str
    detail: str
    phase: str = PHASE_PLAN
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r} for {self.check_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "detail": self.detail,
            "phase": self.phase,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Finding":
        return cls(
            check_id=d["check_id"],
            status=d["status"],
            detail=d.get("detail", ""),
            phase=d.get("phase", PHASE_PLAN),
            evidence=d.get("evidence", {}),
        )


def coverage(findings: list[Finding]) -> dict[str, int]:
    counts = {s: 0 for s in STATUSES}
    for f in findings:
        counts[f.status] += 1
    applicable = counts[PASS] + counts[WARN] + counts[FAIL]
    return {
        "total": len(findings),
        "applicable": applicable,
        "pass": counts[PASS],
        "warn": counts[WARN],
        "fail": counts[FAIL],
        "not_applicable": counts[NA],
        "unavailable": counts[UNAVAILABLE],
    }


def verdict(findings: list[Finding]) -> str:
    statuses = {f.status for f in findings}
    if FAIL in statuses:
        return VERDICT_FAIL
    if WARN in statuses:
        return VERDICT_WARN
    return VERDICT_PASS
