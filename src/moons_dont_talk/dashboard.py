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

try:
    from ._font import font_css
except ImportError:                      # a checkout without the generated font still renders
    def font_css() -> str:
        return ""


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


def _buckets(points: list[tuple[int, float]], limit: int = MAX_POINTS) -> list[tuple[int, float, float, float]]:
    """Reduce to at most `limit` buckets of (step, low, high, last).

    Not strided sampling. Taking every Nth point throws away whatever happened
    between the samples, and what happens between the samples is the loss spike
    this tool exists to catch (D-015). Keeping the min and max of each bucket
    preserves the envelope, so a spike survives decimation as a tall band."""
    if not points:
        return []
    if len(points) <= limit:
        return [(s, v, v, v) for s, v in points]
    per = len(points) / limit
    out = []
    for i in range(limit):
        lo_i, hi_i = int(i * per), int((i + 1) * per)
        chunk = points[lo_i:hi_i] or points[lo_i:lo_i + 1]
        vals = [v for _, v in chunk]
        out.append((chunk[-1][0], min(vals), max(vals), chunk[-1][1]))
    return out


def _fmt_dur(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _chart(points: list[tuple[int, float]], events: Optional[list[tuple[int, str]]] = None) -> str:
    """The loss curve, with the run's own events drawn on it.

    Marking restarts and checkpoints on the x axis is the point. A loss jump at
    a restart boundary is the signature of optimizer, scheduler or RNG state not
    coming back, and it is invisible when the attempts table sits below the
    chart. Every major tracker has had this as an open request for years."""
    if not points:
        return '<p class="empty">No loss reported yet.</p>'
    b = _buckets(points)
    xs = [p[0] for p in b]
    lows = [p[1] for p in b]
    highs = [p[2] for p in b]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(lows), max(highs)
    if x1 == x0:
        x1 = x0 + 1

    # Log scale when the values span more than a decade, which is the usual
    # shape of a loss curve and otherwise crushes everything after step 50 into
    # one flat line. Never with a non-positive value present: log has no answer
    # for those and silently dropping them would hide data.
    log_y = y0 > 0 and y1 / y0 > 10
    import math
    tf = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    t0, t1 = tf(y0), tf(y1)
    if t1 == t0:
        t1 = t0 + max(abs(t0) * 0.1, 1e-6)
    span_x, span_t = x1 - x0, t1 - t0
    iw = CHART_W - PAD_L - PAD_R
    ih = CHART_H - PAD_T - PAD_B

    def px(x: float) -> float:
        return PAD_L + (x - x0) / span_x * iw

    def py(y: float) -> float:
        return PAD_T + (t1 - tf(y)) / span_t * ih

    line = " ".join(f"{px(s):.1f},{py(last):.1f}" for s, _, _, last in b)
    # the min/max envelope as a band behind the line, so a decimated spike still shows
    band = ([f"{px(s):.1f},{py(hi):.1f}" for s, _, hi, _ in b]
            + [f"{px(s):.1f},{py(lo):.1f}" for s, lo, _, _ in reversed(b)])

    grid, labels = [], []
    for i in range(5):
        t = t1 - span_t * i / 4
        y = (10 ** t) if log_y else t
        yy = PAD_T + (t1 - t) / span_t * ih
        grid.append(f'<line x1="{PAD_L}" y1="{yy:.1f}" x2="{CHART_W - PAD_R}" y2="{yy:.1f}" class="grid"/>')
        labels.append(f'<text x="{PAD_L - 8}" y="{yy + 4:.1f}" class="ytick">{y:.4g}</text>')
    for i in range(5):
        x = x0 + span_x * i / 4
        labels.append(f'<text x="{px(x):.1f}" y="{CHART_H - 8}" class="xtick">{int(x):,}</text>')

    marks = []
    for step, kind in (events or []):
        if not (x0 <= step <= x1):
            continue
        mx = px(step)
        cls = "mark-restart" if kind == "restart" else "mark-ckpt"
        label = f"restarted at step {step:,}" if kind == "restart" else f"checkpoint at step {step:,}"
        marks.append(
            f'<line x1="{mx:.1f}" y1="{PAD_T}" x2="{mx:.1f}" y2="{PAD_T + ih}" class="{cls}">'
            f'<title>{html.escape(label)}</title></line>'
        )

    # a handful of native tooltips: <title> inside SVG needs no JavaScript
    dots = []
    every = max(1, len(b) // 40)
    for i in range(0, len(b), every):
        s, _, _, v = b[i]
        dots.append(f'<circle cx="{px(s):.1f}" cy="{py(v):.1f}" r="6" class="hit">'
                    f'<title>step {s:,}  loss {v:.4f}</title></circle>')

    last_s, _, _, last_v = b[-1]
    scale_note = "log scale" if log_y else "linear scale"
    return f"""<svg viewBox="0 0 {CHART_W} {CHART_H}" class="chart" role="img" aria-label="training loss by step, {scale_note}">
  {''.join(grid)}
  {''.join(marks)}
  <polyline points="{' '.join(band)}" class="area"/>
  <polyline points="{line}" class="line"/>
  {''.join(dots)}
  <circle cx="{px(last_s):.1f}" cy="{py(last_v):.1f}" r="4" class="head"/>
  {''.join(labels)}
</svg>"""


MOON_GRID = 15          # odd, so there is a centre pixel
MOON_PX = 7             # size of one moon pixel in SVG units


def _moon(progress: float, live: bool) -> str:
    """The run's progress as a moon phase, drawn one pixel at a time.

    New moon at step zero, full moon at the end. It is the logo, it is the
    name, and it is the one number you want from across the room. A pixel at
    (x, y) on the unit disc is lit when x >= cos(pi * progress) * sqrt(1 - y^2),
    which is the real terminator of a waxing moon rather than a bar sliding
    across a circle."""
    import math

    p = max(0.0, min(1.0, progress))
    k = math.cos(math.pi * p)
    n = MOON_GRID
    size = n * MOON_PX
    lit, dark = [], []
    for row in range(n):
        for col in range(n):
            # pixel centre in [-1, 1]
            x = (col + 0.5) / n * 2 - 1
            y = (row + 0.5) / n * 2 - 1
            if x * x + y * y > 1.0:
                continue
            rect = (col * MOON_PX, row * MOON_PX)
            edge = k * math.sqrt(max(0.0, 1 - y * y))
            (lit if x >= edge else dark).append(rect)

    def draw(cells, cls, stagger):
        out = []
        for i, (cx, cy) in enumerate(cells):
            delay = f' style="animation-delay:{(i % 40) * 18}ms"' if stagger else ""
            out.append(f'<rect x="{cx}" y="{cy}" width="{MOON_PX}" height="{MOON_PX}" class="{cls}"{delay}/>')
        return "".join(out)

    # Each lit pixel glows on its own: a blurred copy of the lit group sits
    # under the crisp one, so light bleeds from every square and pools where
    # they cluster, instead of one soft ring around the whole disc.
    lit_rects = draw(lit, "px-lit", True)

    pct = f"{p * 100:.0f}%"
    phase = ("new" if p < 0.02 else "waxing crescent" if p < 0.25 else "first quarter" if p < 0.3
             else "waxing gibbous" if p < 0.98 else "full")
    return f"""<svg viewBox="-10 -10 {size + 20} {size + 20}" class="moon{' glow' if live else ''}"
     role="img" aria-label="run progress {pct}, moon is {phase}">
  <defs>
    <filter id="mdt-bloom" x="-60%" y="-60%" width="220%" height="220%">
      <feGaussianBlur stdDeviation="3.2" result="soft"/>
      <feGaussianBlur stdDeviation="1.1" result="tight"/>
      <feMerge>
        <feMergeNode in="soft"/><feMergeNode in="soft"/><feMergeNode in="tight"/>
      </feMerge>
    </filter>
  </defs>
  <g class="px-void">{draw(dark, "px-dark", False)}</g>
  <g class="bloom" filter="url(#mdt-bloom)">{lit_rects}</g>
  <g class="crisp">{lit_rects}</g>
</svg>"""


def _stars(seed: int = 7, count: int = 44) -> str:
    """A quiet starfield. Deterministic from a seed so the sky does not jump
    around every time the page rewrites itself mid-run."""
    import random

    rng = random.Random(seed)
    out = []
    for i in range(count):
        left = rng.uniform(0, 100)
        top = rng.uniform(0, 100)
        dur = rng.uniform(2.4, 6.5)
        delay = rng.uniform(0, 5)
        dim = rng.choice([1, 1, 1, 2])
        out.append(
            f'<i style="left:{left:.2f}%;top:{top:.2f}%;width:{dim}px;height:{dim}px;'
            f'animation-duration:{dur:.2f}s;animation-delay:{delay:.2f}s"></i>'
        )
    return f'<div class="sky" aria-hidden="true">{"".join(out)}</div>'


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

    # Extra series the trainer volunteered. Gradient norm first, because it
    # moves before the loss does: the BLOOM and OPT logbooks both record grad
    # norm spiking while the loss still looked fine.
    events_for_charts: list[tuple[int, str]] = []
    for _a in getattr(result, "attempts", []):
        if getattr(_a, "resumed_from_step", None):
            events_for_charts.append((_a.resumed_from_step, "restart"))
    metrics = getattr(result, "metrics", None) or {}
    extra_charts = ""
    panels = []
    for key, title, note in (
        ("grad_norm", "Gradient norm",
         "Spikes here lead the loss. A flat zero is not a calm run, it is a broken one: "
         "no gradient reached the weights."),
        ("lr", "Learning rate",
         "A schedule that jumps at a restart is the schedule failing to restore."),
    ):
        series = sorted(dict(metrics.get(key, [])).items())
        if len(series) < 2:
            continue
        panels.append(
            f'<h3 class="chart-h">{html.escape(title)}</h3>'
            f'<p class="lede">{html.escape(note)}</p>'
            f'<div class="panel">{_chart(series, events_for_charts)}</div>'
        )
    for key, vals in sorted(metrics.items()):
        if key in ("grad_norm", "lr"):
            continue
        series = sorted(dict(vals).items())
        if len(series) < 2:
            continue
        panels.append(
            f'<h3 class="chart-h">{html.escape(key)}</h3>'
            f'<div class="panel">{_chart(series, events_for_charts)}</div>'
        )
    if panels:
        extra_charts = "<h2>What else the run reported</h2>" + "".join(panels)

    events: list[tuple[int, str]] = []
    for a in getattr(result, "attempts", []):
        if getattr(a, "resumed_from_step", None):
            events.append((a.resumed_from_step, "restart"))
    for step in sorted(set(getattr(result, "checkpoints", []) or [])):
        events.append((step, "checkpoint"))
    n_restarts = sum(1 for _, k in events if k == "restart")
    chart_note = (
        f"Dashed red rules mark the {n_restarts} restart(s): a jump there means optimizer, "
        "scheduler or RNG state did not come back."
        if n_restarts else "Faint rules mark checkpoints."
    )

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

    every = int(max(2, getattr(getattr(cfg, "run", None), "dashboard_every_s", 10) or 10))
    refresh = f'<meta http-equiv="refresh" content="{every}">' if live else ""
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
{font_css()}
:root {{
  --bg:#fbfaf8; --panel:#ffffff; --ink:#1b1a18; --ink2:#57534e; --ink3:#8a837c;
  --rule:#e7e3dd; --accent:#2f6f6a; --accent-soft:#2f6f6a1f; --track:#e7e3dd;
  --pass:#2f6f4f; --warn:#9a6b12; --fail:#a33a2a; --na:#8a837c;
  --sky:#eef1f4; --star:#8fa3b8; --moon-lit:#3f7f88; --moon-dark:#cfd8de;
  --moon-glow:#3f7f8833; --moon-bloom:#5fb0b8;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
    --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
    --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
    --track:#2b2f37; --sky:#0d1017; --star:#cfe6ff;
    --moon-lit:#dfeaf5; --moon-dark:#1c2129; --moon-glow:#9fd8ff4d;
    --moon-bloom:#8fd0ff;
  }}
}}
:root[data-theme="dark"] {{
  --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
  --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
  --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
  --track:#2b2f37; --sky:#0d1017; --star:#cfe6ff;
  --moon-lit:#dfeaf5; --moon-dark:#1c2129; --moon-glow:#9fd8ff4d;
    --moon-bloom:#8fd0ff;
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.6 Fredoka,ui-rounded,ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
}}
.wrap {{ max-width:1000px; margin:0 auto; padding:32px 20px 64px; }}
h1 {{ font-size:23px; font-weight:600; margin:0 0 2px; letter-spacing:0; display:flex;
     align-items:center; gap:10px; flex-wrap:wrap; }}

/* ---- the sky, the moon, and the one number you want from across the room */
.hero {{ position:relative; overflow:hidden; border:1px solid var(--rule); border-radius:8px;
        background:var(--sky); padding:22px 22px 18px; margin-bottom:18px; }}
.hero-in {{ position:relative; display:flex; align-items:center; gap:22px; flex-wrap:wrap; }}
.hero-text {{ min-width:200px; }}
.big {{ font-size:36px; font-weight:600; margin:4px 0 4px; letter-spacing:-0.01em;
       font-variant-numeric:tabular-nums; line-height:1; }}
.big span {{ font-size:14px; color:var(--ink3); letter-spacing:0; }}
.sky {{ position:absolute; inset:0; pointer-events:none; }}
.sky i {{ position:absolute; border-radius:50%; background:var(--star);
         animation:twinkle 4s ease-in-out infinite; }}
@keyframes twinkle {{ 0%,100% {{ opacity:.12; transform:scale(.8); }}
                      50% {{ opacity:.85; transform:scale(1); }} }}

.moon {{ width:140px; height:140px; flex:none; }}
.moon .px-void {{ shape-rendering:crispEdges; }}
.moon .crisp {{ shape-rendering:crispEdges; }}
.moon .px-dark {{ fill:var(--moon-dark); }}
.moon .px-lit  {{ fill:var(--moon-lit); animation:litup .5s steps(3) both; }}
/* the bloom layer is the glow: every lit pixel bleeds, and the light pools
   where pixels crowd together, which is what makes it read as pixel art lit
   from behind rather than a disc with a shadow under it */
.moon .bloom {{ opacity:.85; }}
.moon .bloom .px-lit {{ fill:var(--moon-bloom); }}
.moon.glow .bloom {{ animation:breathe 3.6s ease-in-out infinite; }}
@keyframes litup {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
@keyframes breathe {{ 0%,100% {{ opacity:.62; }} 50% {{ opacity:1; }} }}
h2 {{ font-size:15px; text-transform:uppercase; letter-spacing:0.08em; color:var(--ink2);
     margin:36px 0 10px; font-weight:600; }}
h3 {{ font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--ink3);
     margin:20px 0 6px; font-weight:600; }}
h3.chart-h {{ font-size:14px; text-transform:none; letter-spacing:0; color:var(--ink2);
             margin:22px 0 2px; }}
.sub {{ color:var(--ink2); margin:2px 0 0; font-size:13px; }}
.lede {{ color:var(--ink2); font-size:13px; margin:0 0 10px; }}
.live {{ background:var(--accent); color:var(--bg); font-size:11px; font-weight:700;
        letter-spacing:0.1em; padding:2px 7px; border-radius:3px;
        animation:blip 1.6s steps(2) infinite; }}
@keyframes blip {{ 0%,60% {{ opacity:1; }} 61%,100% {{ opacity:.45; }} }}
.verdict {{ display:inline-block; font-weight:700; letter-spacing:0.06em; font-size:12px;
           padding:3px 9px; border-radius:3px; border:1px solid currentColor; }}
.verdict.PASS {{ color:var(--pass); }} .verdict.WARN {{ color:var(--warn); }} .verdict.FAIL {{ color:var(--fail); }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:1px;
         background:var(--rule); border:1px solid var(--rule); border-radius:6px;
         overflow:hidden; margin:18px 0 0; }}
.stat {{ background:var(--panel); padding:12px 14px; margin:0;
         animation:rise .45s ease-out both; }}
.stat:nth-child(2) {{ animation-delay:.05s; }} .stat:nth-child(3) {{ animation-delay:.1s; }}
.stat:nth-child(4) {{ animation-delay:.15s; }} .stat:nth-child(5) {{ animation-delay:.2s; }}
@keyframes rise {{ from {{ opacity:0; transform:translateY(6px); }} }}
.stat dt {{ font-size:11px; text-transform:uppercase; letter-spacing:0.07em; color:var(--ink3); }}
.stat dd {{ margin:3px 0 0; font-size:20px; font-variant-numeric:tabular-nums; letter-spacing:-0.02em; }}
.stat .note {{ display:block; font-size:12px; color:var(--ink3); letter-spacing:0; }}
.bar {{ position:relative; height:10px; background:var(--track); border-radius:2px;
        margin-top:16px; overflow:hidden; image-rendering:pixelated; }}
.bar span {{ display:block; height:100%; background:var(--accent);
            background-image:linear-gradient(90deg,transparent 0 6px,rgba(255,255,255,.22) 6px 8px);
            background-size:8px 100%; animation:crawl 1.1s linear infinite, fill 1s ease-out both; }}
@keyframes crawl {{ to {{ background-position:8px 0; }} }}
@keyframes fill {{ from {{ transform:scaleX(0); transform-origin:left; }} }}
.panel {{ background:var(--panel); border:1px solid var(--rule); border-radius:6px; padding:14px; margin-top:10px;
         overflow-x:auto; }}
.chart {{ width:100%; height:auto; display:block; min-width:520px; }}
.chart .grid {{ stroke:var(--rule); stroke-width:1; }}
.chart .line {{ fill:none; stroke:var(--accent); stroke-width:2; stroke-linejoin:round;
                stroke-dasharray:4000; stroke-dashoffset:4000; animation:draw 1.4s ease-out forwards; }}
@keyframes draw {{ to {{ stroke-dashoffset:0; }} }}
.chart .area {{ fill:var(--accent-soft); stroke:none; }}
.chart .head {{ fill:var(--accent); animation:pop .3s steps(3) 1.3s both, pulse 2.2s ease-in-out 1.6s infinite; }}
@keyframes pop {{ from {{ r:0; }} to {{ r:4; }} }}
@keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.35; }} }}
.chart .hit {{ fill:transparent; }}
.chart .mark-restart {{ stroke:var(--fail); stroke-width:1.5; stroke-dasharray:3 3; }}
.chart .mark-ckpt {{ stroke:var(--ink3); stroke-width:1; stroke-dasharray:1 5;
                     opacity:0; animation:fadein .4s ease-out 1.2s forwards; }}
@keyframes fadein {{ to {{ opacity:.6; }} }}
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
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation:none !important; transition:none !important; }}
  .chart .line {{ stroke-dashoffset:0; }}
  .chart .mark-ckpt {{ opacity:.6; }}
  .moon .px-lit, .stat {{ opacity:1; }}
}}
</style>
</head>
<body>
<div class="wrap">
<div class="hero">
  {_stars()}
  <div class="hero-in">
    {_moon(pct / 100 if target else (1.0 if done else 0.0), live)}
    <div class="hero-text">
      <h1>{html.escape(name)} <span class="verdict {v}">{v}</span> {badge}</h1>
      <p class="big">{done:,}{f" / {target:,}" if target else ""} <span>steps</span></p>
      <p class="sub">{html.escape(cov_line)}</p>
    </div>
  </div>
  {bar}
</div>

<dl class="stats">{''.join(stats)}</dl>
{stopped}

<h2>Loss</h2>
<p class="lede">Falling loss means the optimizer is working. It does not mean the model
learned the thing you wanted. Score it on held-out data before you believe it.
{chart_note}</p>
<div class="panel">{_chart(curve, events)}</div>

{extra_charts}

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
