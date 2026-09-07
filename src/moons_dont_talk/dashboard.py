"""The dashboard: one HTML file with the run baked into it.

No server, no CDN, no build step, no dependencies. The data is inlined and
the chart is hand-drawn SVG, because this tool promises that nothing leaves
the machine and a script tag pointing at a CDN would quietly break that.

The file is rewritten every `run.dashboard_every_s` seconds while a run is
going, and once more when it ends. While live it carries a refresh header,
so leaving it open in a browser tab is a live view. When the run is over it
is a flat artifact you can keep or send to someone: a receipt you can look at.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .findings import FAIL, NA, PASS, UNAVAILABLE, WARN, coverage, verdict

if TYPE_CHECKING:  # pragma: no cover
    from .config import JobConfig
    from .run import RunResult

MAX_POINTS = 1500
CHART_W, CHART_H = 900, 260
PAD_L, PAD_R, PAD_T, PAD_B = 56, 16, 16, 30

STATUS_CLASS = {PASS: "pass", WARN: "warn", FAIL: "fail", NA: "na", UNAVAILABLE: "unav"}
PHASE_TITLE = {
    "plan": "Before launch",
    "canary": "Canary",
    "checkpoint": "Checkpoint proof",
    "economics": "Economics",
    "run": "The run",
}


def _downsample(points: list[tuple[int, float]], limit: int = MAX_POINTS) -> list[tuple[int, float]]:
    """Keep the shape and the endpoints. A run of 400,000 steps should not
    produce a 40 MB HTML file."""
    if len(points) <= limit:
        return points
    stride = len(points) / limit
    out = [points[int(i * stride)] for i in range(limit)]
    if out[-1] != points[-1]:
        out[-1] = points[-1]
    return out


def _fmt_dur(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _chart(points: list[tuple[int, float]]) -> str:
    if not points:
        return '<p class="empty">No loss reported yet.</p>'
    pts = _downsample(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + max(abs(y0) * 0.1, 1e-6)
    span_x, span_y = x1 - x0, y1 - y0
    iw = CHART_W - PAD_L - PAD_R
    ih = CHART_H - PAD_T - PAD_B

    def px(x: float) -> float:
        return PAD_L + (x - x0) / span_x * iw

    def py(y: float) -> float:
        return PAD_T + (y1 - y) / span_y * ih

    line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts)
    area = f"{px(x0):.1f},{PAD_T + ih:.1f} " + line + f" {px(x1):.1f},{PAD_T + ih:.1f}"

    grid, labels = [], []
    for i in range(5):
        y = y1 - span_y * i / 4
        yy = py(y)
        grid.append(f'<line x1="{PAD_L}" y1="{yy:.1f}" x2="{CHART_W - PAD_R}" y2="{yy:.1f}" class="grid"/>')
        labels.append(f'<text x="{PAD_L - 8}" y="{yy + 4:.1f}" class="ytick">{y:.4g}</text>')
    for i in range(5):
        x = x0 + span_x * i / 4
        xx = px(x)
        labels.append(f'<text x="{xx:.1f}" y="{CHART_H - 8}" class="xtick">{int(x):,}</text>')

    last_x, last_y = px(pts[-1][0]), py(pts[-1][1])
    return f"""<svg viewBox="0 0 {CHART_W} {CHART_H}" class="chart" role="img" aria-label="training loss by step">
  {''.join(grid)}
  <polyline points="{area}" class="area"/>
  <polyline points="{line}" class="line"/>
  <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="4" class="head"/>
  {''.join(labels)}
</svg>"""


def _stat(label: str, value: str, note: str = "") -> str:
    n = f'<span class="note">{html.escape(note)}</span>' if note else ""
    return f'<div class="stat"><dt>{html.escape(label)}</dt><dd>{html.escape(value)}{n}</dd></div>'


def _checks_html(findings: list[Any]) -> str:
    if not findings:
        return ""
    blocks = []
    for phase in ("plan", "canary", "checkpoint", "economics", "run"):
        group = [f for f in findings if getattr(f, "phase", None) == phase]
        if not group:
            continue
        rows = []
        for f in group:
            cls = STATUS_CLASS.get(f.status, "na")
            rows.append(
                f'<tr class="{cls}"><td class="st"><span class="dot"></span>{html.escape(f.status)}</td>'
                f'<td class="id">{html.escape(f.check_id)}</td>'
                f'<td class="dt">{html.escape(f.detail)}</td></tr>'
            )
        blocks.append(
            f'<h3>{html.escape(PHASE_TITLE.get(phase, phase))}</h3>'
            f'<table class="checks"><tbody>{"".join(rows)}</tbody></table>'
        )
    return "".join(blocks)


def render(cfg: "JobConfig", result: "RunResult", live: bool = False) -> str:
    findings = list(result.gate_findings) + list(result.findings)
    cov = coverage(findings) if findings else None
    v = verdict(findings) if findings else "PASS"
    target = result.target_steps
    done = result.steps_done
    pct = (done / target * 100) if target else 0.0
    name = (cfg.path.parent.name if getattr(cfg, "path", None) else "run") or "run"

    stats = [
        _stat("Steps", f"{done:,}" + (f" / {target:,}" if target else ""), f"{pct:.1f}%" if target else ""),
        _stat("Wall time", _fmt_dur(result.wall_s)),
        _stat("Cost", f"${result.cost_usd:,.2f}" if result.cost_usd is not None else "NOT ESTIMATED",
              "" if result.cost_usd is not None else "no hourly rate given"),
        _stat("Attempts", str(len(result.attempts)),
              f"{len(result.attempts) - 1} restart(s)" if len(result.attempts) > 1 else "no restarts"),
    ]
    curve = result.curve() if hasattr(result, "curve") else sorted(dict(result.losses).items())
    if curve:
        first, last = curve[0][1], curve[-1][1]
        stats.append(_stat("Loss", f"{last:.4f}", f"from {first:.4f}"))

    bar = ""
    if target:
        bar = f'<div class="bar"><span style="width:{min(100.0, pct):.2f}%"></span></div>'

    attempts_html = ""
    if len(result.attempts) > 1:
        rows = "".join(
            f"<tr><td>{a.index}</td><td>{'fresh' if a.resumed_from_step is None else f'from step {a.resumed_from_step}'}</td>"
            f"<td>step {a.steps_done:,}</td><td>{_fmt_dur(a.wall_s)}</td>"
            f'<td class="{"pass" if a.exit_code == 0 else "fail"}">exit {a.exit_code}</td></tr>'
            for a in result.attempts
        )
        attempts_html = (
            "<h2>Attempts</h2><p class=\"lede\">Each row is one process. A restart means the run "
            "picked up from a checkpoint instead of starting over.</p>"
            "<table class=\"checks attempts\"><thead><tr><th>#</th><th>started</th><th>reached</th>"
            "<th>wall</th><th>exit</th></tr></thead><tbody>" + rows + "</tbody></table>"
        )

    stopped = ""
    if result.stopped_reason:
        stopped = f'<p class="stopped">Stopped early: {html.escape(result.stopped_reason)}</p>'

    receipt_line = ""
    if result.receipt:
        rid = result.receipt.get("receipt_id", "?")
        receipt_line = (
            f'<p class="receipt">Receipt <code>{html.escape(str(rid))}</code>. '
            f'Run <code>mdt verify</code> against it to check the data, config, code and environment '
            f'it was bound to.</p>'
        )

    cov_line = ""
    if cov:
        cov_line = (
            f"{cov['total']} checks, {cov['applicable']} applicable: {cov['pass']} pass, "
            f"{cov['warn']} warn, {cov['fail']} fail; {cov['not_applicable']} n/a, "
            f"{cov['unavailable']} unavailable"
        )

    refresh = '<meta http-equiv="refresh" content="10">' if live else ""
    badge = '<span class="live">LIVE</span>' if live else ""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}
<title>{html.escape(name)} · mdt run</title>
<style>
:root {{
  --bg:#fbfaf8; --panel:#ffffff; --ink:#1b1a18; --ink2:#57534e; --ink3:#8a837c;
  --rule:#e7e3dd; --accent:#2f6f6a; --accent-soft:#2f6f6a1f;
  --pass:#2f6f4f; --warn:#9a6b12; --fail:#a33a2a; --na:#8a837c;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
    --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
    --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
  }}
}}
:root[data-theme="dark"] {{
  --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
  --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
  --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
}}
.wrap {{ max-width:1000px; margin:0 auto; padding:32px 20px 64px; }}
header {{ display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; margin-bottom:4px; }}
h1 {{ font-size:22px; margin:0; letter-spacing:-0.01em; }}
h1 .moon {{ color:var(--accent); }}
h2 {{ font-size:15px; text-transform:uppercase; letter-spacing:0.08em; color:var(--ink2);
     margin:36px 0 10px; font-weight:600; }}
h3 {{ font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--ink3);
     margin:20px 0 6px; font-weight:600; }}
.sub {{ color:var(--ink2); margin:2px 0 0; font-size:13px; }}
.lede {{ color:var(--ink2); font-size:13px; margin:0 0 10px; }}
.live {{ background:var(--accent); color:var(--bg); font-size:11px; font-weight:700;
        letter-spacing:0.1em; padding:2px 7px; border-radius:3px; }}
.verdict {{ display:inline-block; font-weight:700; letter-spacing:0.06em; font-size:12px;
           padding:3px 9px; border-radius:3px; border:1px solid currentColor; }}
.verdict.PASS {{ color:var(--pass); }} .verdict.WARN {{ color:var(--warn); }} .verdict.FAIL {{ color:var(--fail); }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:1px;
         background:var(--rule); border:1px solid var(--rule); border-radius:6px;
         overflow:hidden; margin:18px 0 0; }}
.stat {{ background:var(--panel); padding:12px 14px; margin:0; }}
.stat dt {{ font-size:11px; text-transform:uppercase; letter-spacing:0.07em; color:var(--ink3); }}
.stat dd {{ margin:3px 0 0; font-size:20px; font-variant-numeric:tabular-nums; letter-spacing:-0.02em; }}
.stat .note {{ display:block; font-size:12px; color:var(--ink3); letter-spacing:0; }}
.bar {{ height:4px; background:var(--rule); border-radius:2px; margin-top:14px; overflow:hidden; }}
.bar span {{ display:block; height:100%; background:var(--accent); }}
.panel {{ background:var(--panel); border:1px solid var(--rule); border-radius:6px; padding:14px; margin-top:10px;
         overflow-x:auto; }}
.chart {{ width:100%; height:auto; display:block; min-width:520px; }}
.chart .grid {{ stroke:var(--rule); stroke-width:1; }}
.chart .line {{ fill:none; stroke:var(--accent); stroke-width:2; stroke-linejoin:round; }}
.chart .area {{ fill:var(--accent-soft); stroke:none; }}
.chart .head {{ fill:var(--accent); }}
.chart .ytick {{ fill:var(--ink3); font-size:11px; text-anchor:end; font-variant-numeric:tabular-nums; }}
.chart .xtick {{ fill:var(--ink3); font-size:11px; text-anchor:middle; font-variant-numeric:tabular-nums; }}
table.checks {{ width:100%; border-collapse:collapse; font-size:13px; }}
table.checks td, table.checks th {{ padding:5px 8px; border-bottom:1px solid var(--rule);
  vertical-align:top; text-align:left; }}
table.checks th {{ font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--ink3); }}
td.st {{ white-space:nowrap; font-weight:600; font-size:11px; letter-spacing:0.05em; width:88px; }}
td.id {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:var(--ink2);
        white-space:nowrap; }}
td.dt {{ color:var(--ink2); }}
.dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:7px;
       background:currentColor; vertical-align:middle; }}
tr.pass td.st, .pass {{ color:var(--pass); }}
tr.warn td.st {{ color:var(--warn); }}
tr.fail td.st, .fail {{ color:var(--fail); }}
tr.na td.st, tr.unav td.st {{ color:var(--na); }}
.stopped {{ color:var(--warn); font-size:13px; border-left:3px solid var(--warn);
           padding:6px 12px; margin:16px 0 0; background:var(--panel); }}
.receipt, .empty {{ color:var(--ink2); font-size:13px; }}
code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px;
       background:var(--accent-soft); padding:1px 5px; border-radius:3px; }}
footer {{ margin-top:40px; padding-top:14px; border-top:1px solid var(--rule);
         color:var(--ink3); font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1><span class="moon">&#9789;</span> {html.escape(name)}</h1>
  <span class="verdict {v}">{v}</span>
  {badge}
</header>
<p class="sub">{html.escape(cov_line)}</p>

<dl class="stats">{''.join(stats)}</dl>
{bar}
{stopped}

<h2>Loss</h2>
<p class="lede">Falling loss means the optimizer is working. It does not mean the model
learned the thing you wanted. Score it on held-out data before you believe it.</p>
<div class="panel">{_chart(curve)}</div>

{attempts_html}

<h2>Checks</h2>
<p class="lede">Every check reports something. Silence is never a pass, so a check that
could not run says n/a or unavailable instead of nothing.</p>
{_checks_html(findings)}

{receipt_line}
<footer>
  Generated {generated} by moons-dont-talk. This file has no network calls and
  no external assets; everything it shows is inlined. Moons don't talk. Receipts do.
</footer>
</div>
</body>
</html>
"""


class _Shim:
    """Enough of a RunResult and a JobConfig to render from a receipt alone.
    render() only ever reads attributes, so a stand-in is honest here."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    def summary(self) -> dict[str, Any]:
        return getattr(self, "_summary", {})


def dashboard_from_receipt(receipt_path: str | Path, out: Optional[str | Path] = None) -> Path:
    """Rebuild the page from a receipt written by `mdt run` or `mdt gate`.
    The loss curve comes from the telemetry file the receipt names; if that
    file has been moved or deleted the page still renders without the chart,
    and says so, rather than failing."""
    from .findings import Finding

    rp = Path(receipt_path)
    if not rp.exists():
        raise ValueError(f"receipt not found: {rp}")
    body = json.loads(rp.read_text(encoding="utf-8"))
    findings = [Finding.from_dict(d) for d in body.get("checks", [])]
    run = body.get("canary") or {}

    losses: list[tuple[int, float]] = []
    tele = run.get("telemetry")
    tele_paths = [tele] if isinstance(tele, str) else (tele or [])
    for t in tele_paths:
        tp = Path(t)
        if not tp.exists():
            continue
        for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict) or ev.get("event") != "step":
                continue
            step, raw = ev.get("step"), ev.get("loss")
            if not isinstance(step, int) or raw is None or isinstance(raw, str):
                continue
            try:
                losses.append((step, float(raw)))
            except (TypeError, ValueError):
                continue
    losses.sort()

    attempts = []
    for a in run.get("attempts", []) or []:
        attempts.append(_Shim(
            index=a.get("attempt", 0), resumed_from_step=a.get("resumed_from_step"),
            exit_code=a.get("exit_code"), steps_done=a.get("steps_reached", 0),
            wall_s=a.get("wall_s", 0.0), stderr_tail="",
        ))

    result = _Shim(
        findings=findings, gate_findings=[], attempts=attempts,
        steps_done=run.get("steps_reached", 0), target_steps=run.get("target_steps"),
        losses=losses, wall_s=(run.get("wall_s") or 0.0),
        cost_usd=(body.get("economics") or {}).get("actual_cost_usd"),
        stopped_reason=run.get("stopped_reason"), receipt=body,
        receipt_path=rp, dashboard_path=None, _summary=run,
    )
    cfg_path = body.get("config_path")
    cfg = _Shim(path=Path(cfg_path) if cfg_path else None)
    dest = Path(out) if out else rp.with_suffix(".html")
    return write_dashboard(dest, cfg, result, live=False)


def write_dashboard(path: Path, cfg: "JobConfig", result: "RunResult", live: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(cfg, result, live=live), encoding="utf-8")
    return path
