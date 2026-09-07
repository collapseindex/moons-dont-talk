"""Terminal report. One line per check, coverage line, verdict line."""

from __future__ import annotations

from typing import Any, Optional

from . import ENGINE_NAME, __version__
from .findings import FAIL, NA, PASS, UNAVAILABLE, WARN, Finding, coverage, verdict
from .receipt import INVALID, STALE, TAMPERED, VALID, VerifyResult

PHASE_ORDER = ("plan", "canary", "checkpoint", "economics", "run")
STATUS_LABEL = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", NA: "n/a ", UNAVAILABLE: "UNAV"}
VERDICT_LINE = {
    PASS: "PASS: cleared to launch.",
    WARN: "WARN: cleared with warnings. Read them.",
    FAIL: "FAIL: do not launch. Moons don't talk. Receipts do.",
}
# `run` reports on something that already happened, so the gate's wording
# ("cleared to launch") would be wrong by tense.
RUN_VERDICT_LINE = {
    PASS: "PASS: the run finished and the receipt says so.",
    WARN: "WARN: the run finished with warnings. Read them.",
    FAIL: "FAIL: the run did not finish. Moons don't talk. Receipts do.",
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


def render_run(result: Any) -> str:
    """The run's own report. Same shape as the gate's, plus what the run cost."""
    findings = list(result.gate_findings) + list(result.findings)
    parts = [header(), render_findings(findings), render_coverage(findings)]
    s = result.summary()
    line = f"run: {s['steps_reached']:,} steps"
    if s.get("target_steps"):
        line += f" of {s['target_steps']:,}"
    line += f" in {s['wall_s'] / 3600:.2f} h"
    if s.get("cost_usd") is not None:
        line += f", ${s['cost_usd']:,.2f}"
    else:
        line += ", cost NOT ESTIMATED"
    if len(result.attempts) > 1:
        line += f", {len(result.attempts) - 1} restart(s)"
    parts.append(line)
    if s.get("first_loss") is not None and s.get("last_loss") is not None:
        parts.append(f"loss: {s['first_loss']:.4f} -> {s['last_loss']:.4f}")
    if result.dashboard_path:
        parts.append(f"dashboard: {result.dashboard_path}")
    if result.receipt:
        parts.append(f"receipt: {result.receipt['receipt_id']} -> {result.receipt_path}")
    parts.append(f"verdict: {RUN_VERDICT_LINE[verdict(findings)]}")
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
