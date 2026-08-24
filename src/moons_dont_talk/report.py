"""Terminal report. One line per check, coverage line, verdict line."""

from __future__ import annotations

from typing import Any, Optional

from . import ENGINE_NAME, __version__
from .findings import FAIL, NA, PASS, UNAVAILABLE, WARN, Finding, coverage, verdict
from .receipt import INVALID, STALE, TAMPERED, VALID, VerifyResult

PHASE_ORDER = ("plan", "canary", "checkpoint", "economics")
STATUS_LABEL = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", NA: "n/a ", UNAVAILABLE: "UNAV"}
VERDICT_LINE = {
    PASS: "PASS: cleared to launch.",
    WARN: "WARN: cleared with warnings. Read them.",
    FAIL: "FAIL: do not launch. Moons don't talk. Receipts do.",
}


def header() -> str:
    return f"{ENGINE_NAME} v{__version__}"


def render_findings(findings: list[Finding]) -> str:
    lines = []
    for phase in PHASE_ORDER:
        group = [f for f in findings if f.phase == phase]
        if not group:
            continue
        lines.append(f"[{phase}]")
        for f in group:
            lines.append(f"  {STATUS_LABEL[f.status]}  {f.check_id:<28} {f.detail}")
    return "\n".join(lines)


def render_coverage(findings: list[Finding]) -> str:
    c = coverage(findings)
    return (
        f"coverage: {c['total']} checks, {c['applicable']} applicable: "
        f"{c['pass']} pass, {c['warn']} warn, {c['fail']} fail; "
        f"{c['not_applicable']} n/a, {c['unavailable']} unavailable"
    )


def render_gate(findings: list[Finding], receipt: Optional[dict[str, Any]], receipt_path: Optional[str], economics: Optional[dict[str, Any]]) -> str:
    v = verdict(findings)
    parts = [header(), render_findings(findings), render_coverage(findings)]
    if economics and economics.get("projected_hours") is not None:
        cost = economics.get("projected_cost_usd")
        cost_s = f"${cost:,.2f}" if cost is not None else "NOT ESTIMATED"
        parts.append(f"projection: {economics['projected_hours']:.2f} h, cost {cost_s}")
    if receipt:
        parts.append(f"receipt: {receipt['receipt_id']} -> {receipt_path}")
    parts.append(f"verdict: {VERDICT_LINE[v]}")
    return "\n".join(parts)


def render_verify(res: VerifyResult) -> str:
    lines = [header()]
    rid = (res.receipt or {}).get("receipt_id", "?")
    lines.append(f"receipt {rid}: {res.status}")
    if res.receipt:
        lines.append(f"  issued {res.receipt.get('created_at')} with verdict {res.receipt.get('verdict')}")
    for r in res.reasons:
        lines.append(f"  - {r}")
    tail = {
        VALID: "the verdict still applies.",
        STALE: "the verdict applies to a slightly different environment; re-run the gate to be sure.",
        INVALID: "the verdict no longer applies. Re-run the gate.",
        TAMPERED: "this receipt has been edited. Do not trust it.",
    }
    lines.append(tail[res.status])
    return "\n".join(lines)
