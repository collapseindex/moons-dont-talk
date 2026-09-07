"""`mdt ui`: the five stages of a training run, in a browser, on your machine.

    mdt ui                      # http://127.0.0.1:8765
    mdt ui --port 9000 --dir ./myjob

The dashboard is a file. This is an app, because uploading a dataset, editing a
config and pressing launch cannot be done by a page that was rendered before you
arrived. So there is a server, and the promise it keeps is stated precisely:

    it binds to 127.0.0.1 and nothing else,
    it makes no outbound request unless you ask it to fetch a public dataset,
    it has no dependency beyond PyYAML, and
    nothing is uploaded anywhere: a "dataset" is a path on this machine.

Five stages, in the order the work happens:

    1  Dataset    point at a file, look at the rows, run the checks
    2  Setup      pick the model and the numbers; this writes mdt.yaml
    3  Preflight  the gate, before anything expensive starts
    4  Training   the run, live, with the moon
    5  After      the receipt, the dashboard, the checkpoints
"""

from __future__ import annotations

import html
import json
import threading
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from . import __version__
from .approval import APPROVED, NOT_IMPORTED, approve, status as approval_status, summarise
from .theme import MOON_CSS, REDUCED_MOTION, TOKENS, base_css, font_css, moon_svg, stars

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PREVIEW_ROWS = 25
MAX_SCAN_BYTES = 64 * 1024 * 1024      # do not read a 40 GB file to count its rows
# A column with more distinct values than this is an identifier or free text, not
# a class, and a bar chart of 8,000 bars tells nobody anything.
MAX_CLASSES = 60
CLASS_HINTS = ("label", "class", "category", "target", "kind", "type", "source",
               "species", "split", "lang", "language", "intent", "sentiment", "answer")

STAGES = [
    ("dataset", "Dataset", "point at a file, look at the rows, run the checks"),
    ("setup", "Setup", "pick the model and the numbers"),
    ("preflight", "Preflight", "the gate, before anything expensive starts"),
    ("training", "Training", "the run, live"),
    ("after", "After", "the receipt, the dashboard, the checkpoints"),
]


# ---------------------------------------------------------------- state
@dataclass
class Session:
    """What the app knows. Everything durable is the config file on disk; this
    is the working copy plus whatever the last action found."""

    work_dir: Path
    dataset: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    gate: Optional[dict[str, Any]] = None
    run_thread: Optional[threading.Thread] = None
    run_result: Any = None
    run_lines: list[str] = field(default_factory=list)
    run_error: Optional[str] = None

    @property
    def config_path(self) -> Path:
        return self.work_dir / "mdt.yaml"

    def stage_done(self, name: str) -> bool:
        if name == "dataset":
            return bool(self.dataset.get("ok"))
        if name == "setup":
            if not self.config_path.exists():
                return False
            st = approval_status(self.config_path)
            return not st.blocks_run
        if name == "preflight":
            return bool(self.gate)
        if name == "training":
            return self.run_result is not None
        if name == "after":
            return self.run_result is not None
        return False


#: The session of last resort. A server carries its own (`server.session`), which
#: is what the handler reads; this exists so `serve()` and a bare handler agree.
SESSION: Optional[Session] = None


class App(ThreadingHTTPServer):
    """A server that owns its session, so two of them cannot share one."""

    daemon_threads = True
    # socketserver defaults to a backlog of 5. A browser opening a page while
    # the training view is polling can exceed that, and a refused connection
    # reads as "the server crashed" rather than "the queue was full".
    request_queue_size = 128
    allow_reuse_address = True

    def __init__(self, addr, handler, session: "Session"):
        super().__init__(addr, handler)
        self.session = session
        base_css()          # build the stylesheet once, before the first request


# ---------------------------------------------------------------- dataset reading
def read_rows(path: Path, limit: int = PREVIEW_ROWS) -> dict[str, Any]:
    """Read enough of a local JSONL or CSV to show it and judge it.

    Never loads the whole file: a preview is a preview, and the row count stops
    being exact past MAX_SCAN_BYTES rather than pretending or hanging."""
    if not path.exists():
        return {"ok": False, "error": f"no such file: {path}"}
    if path.is_dir():
        return {"ok": False, "error": f"{path} is a directory; point at a file"}

    size = path.stat().st_size
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []
    total = 0
    truncated = False
    malformed = 0
    # value counts per column, capped: the moment a column exceeds MAX_CLASSES
    # distinct values it stops being a class column and we stop paying for it
    counts: dict[str, dict[str, int]] = {}
    wide: set[str] = set()

    def tally(row: dict[str, Any]) -> None:
        for key, val in row.items():
            if key in wide or isinstance(val, (dict, list)):
                continue
            text = "" if val is None else str(val)
            if len(text) > 120:                       # free text, not a class
                wide.add(key)
                counts.pop(key, None)
                continue
            bucket = counts.setdefault(key, {})
            if text not in bucket and len(bucket) >= MAX_CLASSES:
                wide.add(key)
                counts.pop(key, None)
                continue
            bucket[text] = bucket.get(text, 0) + 1

    try:
        if suffix in (".jsonl", ".ndjson", ".json"):
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                read = 0
                for line in fh:
                    read += len(line.encode("utf-8", "ignore"))
                    line = line.strip()
                    if not line:
                        continue
                    total += 1
                    try:
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            obj = {"value": obj}
                        tally(obj)
                        if len(rows) < limit:
                            rows.append(obj)
                    except json.JSONDecodeError:
                        if len(rows) < limit:
                            malformed += 1
                            rows.append({"__malformed__": line[:200]})
                    if read > MAX_SCAN_BYTES:
                        truncated = True
                        break
        elif suffix in (".csv", ".tsv"):
            import csv

            delim = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                for i, row in enumerate(reader):
                    total += 1
                    row = dict(row)
                    tally(row)
                    if len(rows) < limit:
                        rows.append(row)
                    if i % 5000 == 0 and fh.tell() > MAX_SCAN_BYTES:
                        truncated = True
                        break
        else:
            return {"ok": False, "error": f"unsupported file type {suffix or '(none)'}; "
                                          "JSONL, NDJSON, CSV and TSV are read directly"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    columns: list[str] = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)

    return {
        "ok": True, "path": str(path), "bytes": size, "rows_seen": total,
        "exact_count": not truncated, "columns": columns, "preview": rows,
        "malformed_in_preview": malformed,
        "distributions": distributions(counts, total, columns),
    }


def distributions(counts: dict[str, dict[str, int]], total: int,
                  columns: list[str]) -> list[dict[str, Any]]:
    """Columns that look like classes, with their counts and shares.

    A column qualifies when it has between two and MAX_CLASSES distinct values.
    Columns whose names say "label" or "split" come first, because those are the
    ones whose balance actually decides whether a run is worth starting."""
    out = []
    for key, bucket in counts.items():
        if not (2 <= len(bucket) <= MAX_CLASSES):
            continue
        seen = sum(bucket.values())
        values = sorted(bucket.items(), key=lambda kv: (-kv[1], kv[0]))
        biggest = values[0][1]
        out.append({
            "column": key,
            "distinct": len(bucket),
            "counted": seen,
            "hinted": any(h in key.lower() for h in CLASS_HINTS),
            "values": [
                {"value": v, "count": c,
                 "pct": (c / seen * 100) if seen else 0.0,
                 "rel": (c / biggest) if biggest else 0.0}
                for v, c in values
            ],
        })
    out.sort(key=lambda d: (not d["hinted"], d["distinct"], columns.index(d["column"])
                            if d["column"] in columns else 99))
    return out


def quick_checks(info: dict[str, Any], path: Path) -> list[dict[str, str]]:
    """The checks that are cheap and always worth knowing. dinostomp does the
    real battery; this is the part that answers 'is this file what I think'."""
    out: list[dict[str, str]] = []

    def add(status: str, name: str, detail: str) -> None:
        out.append({"status": status, "check": name, "detail": detail})

    n = info.get("rows_seen", 0)
    add("PASS" if n else "FAIL", "rows-present",
        f"{n:,} rows{'' if info.get('exact_count') else ' (stopped counting; file is large)'}")

    cols = info.get("columns") or []
    add("PASS" if cols else "FAIL", "columns-present",
        ", ".join(cols[:12]) + ("…" if len(cols) > 12 else "") if cols else "no columns found")

    bad = info.get("malformed_in_preview", 0)
    add("PASS" if not bad else "FAIL", "rows-parse",
        "every previewed row parsed" if not bad else f"{bad} of the previewed rows did not parse")

    # exact duplicates over the preview only, and it says so
    preview = info.get("preview") or []
    seen, dupes = set(), 0
    for r in preview:
        key = json.dumps(r, sort_keys=True, default=str)
        if key in seen:
            dupes += 1
        seen.add(key)
    add("PASS" if not dupes else "WARN", "duplicates-in-preview",
        f"{dupes} duplicate rows among the first {len(preview)}"
        + ("" if not dupes else "; run the full check below"))

    # a column that never varies is usually a mistake
    if preview and cols:
        flat = [c for c in cols if len({json.dumps(r.get(c), default=str) for r in preview}) == 1]
        add("PASS" if not flat else "WARN", "columns-vary",
            "every column varies across the preview" if not flat
            else "constant across the preview: " + ", ".join(flat[:6]))

    dists = info.get("distributions") or []
    labelled = [d for d in dists if d["hinted"]] or dists[:1]
    if not labelled:
        add("UNAVAILABLE", "class-balance",
            "no column looks like a class: every column is unique, free text, or "
            f"has more than {MAX_CLASSES} distinct values")
    else:
        d = labelled[0]
        smallest = d["values"][-1]
        status = "PASS" if smallest["pct"] >= 5 else "WARN"
        add(status, "class-balance",
            f"{d['column']}: {d['distinct']} classes, smallest is "
            f"{smallest['value'] or '(empty)'} at {smallest['pct']:.1f}%"
            + ("" if status == "PASS" else "; a class this rare is hard to learn and easy to "
                                           "score well on by ignoring"))

    add("UNAVAILABLE", "dinostomp",
        "the full battery (near-duplicates, split leakage, answer leakage, label balance) "
        "runs in dinostomp; this page does not shell out to it yet")
    return out


# ---------------------------------------------------------------- pages
def layout(active: str, body: str, session: Optional[Session]) -> str:
    nav = []
    for i, (slug, title, blurb) in enumerate(STAGES, start=1):
        done = session.stage_done(slug) if session else False
        cls = " active" if slug == active else ""
        cls += " done" if done else ""
        tick = '<span class="tick">✓</span>' if done else f'<span class="num">{i}</span>'
        nav.append(
            f'<a class="step{cls}" href="/{slug}">{tick}'
            f'<span class="lbl"><b>{html.escape(title)}</b>'
            f'<em>{html.escape(blurb)}</em></span></a>'
        )
    where = session.work_dir if session else Path(".")
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(active)} · mdt</title>
<link rel="stylesheet" href="/assets/base.css">
<style>
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
       font:15px/1.6 Fredoka,ui-rounded,ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;
       display:flex; min-height:100vh; }}
aside {{ width:260px; flex:none; background:var(--sky); border-right:1px solid var(--rule);
        padding:20px 14px; position:relative; overflow:hidden; }}
aside .brand {{ display:flex; align-items:center; gap:10px; margin:0 6px 22px;
               position:relative; z-index:1; }}
aside .brand b {{ font-size:15px; font-weight:600; letter-spacing:-0.01em; }}
aside .brand em {{ display:block; font-style:normal; font-size:11px; color:var(--ink3); }}
.step {{ display:flex; gap:11px; align-items:flex-start; padding:9px 10px; border-radius:7px;
        text-decoration:none; color:var(--ink2); position:relative; z-index:1; margin-bottom:2px; }}
.step:hover {{ background:var(--accent-soft); }}
.step.active {{ background:var(--panel); color:var(--ink); box-shadow:0 1px 3px #0000000f; }}
.step .num, .step .tick {{ flex:none; width:22px; height:22px; border-radius:50%;
  display:grid; place-items:center; font-size:11px; font-weight:600;
  background:var(--rule); color:var(--ink2); margin-top:1px; }}
.step.done .tick {{ background:var(--pass); color:var(--bg); }}
.step.active .num {{ background:var(--accent); color:var(--bg); }}
.step .lbl b {{ font-size:14px; font-weight:600; display:block; }}
.step .lbl em {{ font-style:normal; font-size:11.5px; color:var(--ink3); line-height:1.35;
                display:block; margin-top:1px; }}
aside .foot {{ position:absolute; bottom:14px; left:20px; right:14px; font-size:11px;
              color:var(--ink3); z-index:1; }}
main {{ flex:1; padding:30px 34px 70px; max-width:1000px; }}
h1 {{ font-size:24px; font-weight:600; margin:0 0 4px; letter-spacing:-0.01em; }}
h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.08em; color:var(--ink2);
     margin:30px 0 8px; font-weight:600; }}
.lede {{ color:var(--ink2); margin:0 0 18px; max-width:64ch; }}
.panel {{ background:var(--panel); border:1px solid var(--rule); border-radius:8px;
         padding:16px; margin-bottom:14px; overflow-x:auto; }}
label {{ display:block; font-size:12px; color:var(--ink3); margin:0 0 4px;
        text-transform:uppercase; letter-spacing:.05em; }}
input, select {{ font:inherit; font-size:14px; padding:9px 11px; border:1px solid var(--rule);
  border-radius:6px; background:var(--bg); color:var(--ink); width:100%; }}
input:focus, select:focus {{ outline:2px solid var(--accent); outline-offset:1px; }}
.row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px;
       margin-bottom:12px; }}
button {{ font:inherit; font-weight:600; font-size:14px; padding:10px 18px; border:0;
  border-radius:6px; background:var(--accent); color:var(--bg); cursor:pointer; }}
button:hover {{ filter:brightness(1.08); }}
button[disabled] {{ opacity:.45; cursor:default; filter:none; }}
button.ghost {{ background:transparent; color:var(--accent); border:1px solid var(--accent); }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:left; padding:6px 9px; border-bottom:1px solid var(--rule);
         vertical-align:top; max-width:340px; overflow:hidden; text-overflow:ellipsis;
         white-space:nowrap; }}
th {{ font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink3); }}
td.mono, .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; }}
.st {{ font-weight:600; font-size:11px; letter-spacing:.05em; white-space:nowrap; width:96px; }}
.PASS {{ color:var(--pass); }} .WARN {{ color:var(--warn); }}
.FAIL {{ color:var(--fail); }} .UNAVAILABLE, .NA {{ color:var(--na); }}
.dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px;
       background:currentColor; vertical-align:middle; }}
.note {{ font-size:12.5px; color:var(--ink3); }}
.err {{ color:var(--fail); border-left:3px solid var(--fail); padding:8px 12px;
       background:var(--panel); border-radius:0 6px 6px 0; }}
.big {{ font-size:36px; font-weight:600; letter-spacing:-0.01em; font-variant-numeric:tabular-nums;
       line-height:1; margin:6px 0; }}
.hero {{ display:flex; gap:22px; align-items:center; background:var(--sky);
        border:1px solid var(--rule); border-radius:8px; padding:20px; position:relative;
        overflow:hidden; margin-bottom:16px; }}
.hero > * {{ position:relative; z-index:1; }}
.bar {{ height:10px; background:var(--track); border-radius:2px; overflow:hidden; margin-top:12px; }}
.bar span {{ display:block; height:100%; background:var(--accent);
   background-image:linear-gradient(90deg,transparent 0 6px,rgba(255,255,255,.22) 6px 8px);
   background-size:8px 100%; animation:crawl 1.1s linear infinite; }}
@keyframes crawl {{ to {{ background-position:8px 0; }} }}
table.kv td {{ white-space:normal; }}
table.kv td.k {{ color:var(--ink3); width:190px; font-size:12px; text-transform:uppercase;
                letter-spacing:.04em; }}
table.kv td.money {{ font-weight:600; color:var(--warn); }}
.banner {{ border-left:3px solid var(--accent); background:var(--panel); padding:10px 14px;
          border-radius:0 6px 6px 0; margin-bottom:12px; font-size:14px; }}
.banner.stale {{ border-left-color:var(--fail); }}
.dist-h {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px;
           margin-bottom:8px; }}
.dist {{ display:grid; grid-template-columns:minmax(90px,190px) 1fr 52px 68px; gap:10px;
        align-items:center; font-size:13px; padding:2px 0; }}
.dist .k {{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--ink2); }}
.dist .track {{ background:var(--track); border-radius:2px; height:14px; overflow:hidden; }}
.dist .track i {{ display:block; height:100%; background:var(--accent); border-radius:2px;
                 animation:grow .5s ease-out both; transform-origin:left; }}
@keyframes grow {{ from {{ transform:scaleX(0); }} }}
.dist .v {{ text-align:right; font-variant-numeric:tabular-nums; font-weight:600; }}
.dist .n {{ text-align:right; font-variant-numeric:tabular-nums; color:var(--ink3);
           font-size:12px; }}
pre {{ font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12px; white-space:pre-wrap;
      margin:0; color:var(--ink2); max-height:320px; overflow:auto; }}
</style></head><body>
<aside>
  {stars(3, 26)}
  <div class="brand">{moon_svg(0.62, True, "moon-sm")}
    <div><b>moons-dont-talk</b><em>v{__version__} · {html.escape(str(where))}</em></div></div>
  {"".join(nav)}
  <div class="foot">Serving on {HOST} only. Nothing is uploaded anywhere.</div>
</aside>
<main>{body}</main>
</body></html>"""


def page_dataset(s: Session) -> str:
    d = s.dataset
    body = f"""<h1>1 · Dataset</h1>
<p class="lede">Point at a file on this machine. Nothing is uploaded: mdt reads the path
you give it, in place. JSONL, NDJSON, CSV and TSV are read directly.</p>
<div class="panel">
  <label for="p">Path to the dataset</label>
  <div class="row" style="grid-template-columns:1fr auto">
    <input id="p" placeholder="data/train.jsonl" value="{html.escape(str(d.get('path', '')))}">
    <button onclick="inspect()">Look at it</button>
  </div>
  <p class="note">A Hugging Face dataset id fetches over the network, which is the one
  outbound request this app makes, and only when you ask for it. Not wired up yet.</p>
</div>
<div id="out"></div>
<script>
async function inspect() {{
  const path = document.getElementById('p').value.trim();
  if (!path) return;
  const out = document.getElementById('out');
  out.innerHTML = '<div class="panel">Reading…</div>';
  const r = await fetch('/api/dataset', {{method:'POST', headers:{{'content-type':'application/json'}},
                                          body: JSON.stringify({{path}})}});
  const j = await r.json();
  if (!j.ok) {{ out.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }}
  let h = '<h2>What is in it</h2><div class="panel"><div class="row">'
    + stat('Rows', j.rows_seen.toLocaleString() + (j.exact_count ? '' : '+'))
    + stat('Columns', j.columns.length)
    + stat('Size', (j.bytes/1048576).toFixed(2) + ' MB')
    + '</div></div>';
  if (j.distributions && j.distributions.length) {{
    h += '<h2>Classes</h2>';
    for (const d of j.distributions) {{
      h += '<div class="panel"><div class="dist-h"><b>' + esc(d.column) + '</b>'
        + '<span class="note">' + d.distinct + ' distinct'
        + (d.counted < j.rows_seen ? ' · counted over ' + d.counted.toLocaleString() + ' rows' : '')
        + '</span></div>';
      for (const v of d.values) {{
        h += '<div class="dist"><span class="k" title="' + esc(v.value) + '">'
          + esc(v.value === '' ? '(empty)' : v.value) + '</span>'
          + '<span class="track"><i style="width:' + (v.rel*100).toFixed(2) + '%"></i></span>'
          + '<span class="v">' + v.pct.toFixed(1) + '%</span>'
          + '<span class="n">' + v.count.toLocaleString() + '</span></div>';
      }}
      h += '</div>';
    }}
  }}
  h += '<h2>Checks</h2><div class="panel"><table><tbody>';
  for (const c of j.checks) h += '<tr><td class="st ' + c.status + '"><span class="dot"></span>'
    + c.status + '</td><td class="mono">' + esc(c.check) + '</td><td>' + esc(c.detail) + '</td></tr>';
  h += '</tbody></table></div>';
  h += '<h2>First ' + j.preview.length + ' rows</h2><div class="panel"><table><thead><tr>';
  for (const c of j.columns) h += '<th>' + esc(c) + '</th>';
  h += '</tr></thead><tbody>';
  for (const row of j.preview) {{
    h += '<tr>';
    for (const c of j.columns) {{
      let v = row[c]; if (v === undefined) v = '';
      if (typeof v === 'object') v = JSON.stringify(v);
      h += '<td title="' + esc(String(v)) + '">' + esc(String(v).slice(0,160)) + '</td>';
    }}
    h += '</tr>';
  }}
  h += '</tbody></table></div><p><a href="/setup"><button>Next: pick a model →</button></a></p>';
  out.innerHTML = h;
}}
function stat(k,v) {{ return '<div><label>'+k+'</label><div class="big" style="font-size:24px">'+v+'</div></div>'; }}
function esc(x) {{ return String(x).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]); }}
{"inspect();" if d.get("path") else ""}
</script>"""
    return layout("dataset", body, s)


def page_review(s: Session, st) -> str:
    """What an agent proposed, and the one button that lets it run.

    The form is not shown here on purpose. If the reviewer can edit the numbers
    in the same motion as approving them, the approval stops meaning "I read
    this" and starts meaning "I was here". Editing is a separate act: change the
    file, and the approval voids itself."""
    from .config import ConfigError, load_config

    try:
        cfg = load_config(s.config_path)
        shown = summarise(cfg)
        problem = ""
    except ConfigError as exc:
        shown, problem = {}, str(exc)

    imp = st.imported or {}
    rows = "".join(
        f'<tr><td class="k">{html.escape(k)}</td>'
        f'<td class="{"money" if k.startswith("stops") or "rate" in k else ""}">'
        f"{html.escape(str(v))}</td></tr>"
        for k, v in shown.items()
    )
    raw = s.config_path.read_text(encoding="utf-8") if s.config_path.exists() else ""
    banner = (
        f'<div class="banner {"stale" if st.state != APPROVED else ""}">'
        f"<b>{'This config changed after it was approved.' if st.state == 'STALE' else 'Somebody else wrote this config.'}</b> "
        f"{html.escape(st.detail)}</div>"
    )
    note = f'<p class="note">Note from the author: {html.escape(imp["note"])}</p>' if imp.get("note") else ""
    err = f'<div class="err">{html.escape(problem)}</div>' if problem else ""

    body = f"""<h1>2 · Review</h1>
<p class="lede">This job was written by <b>{html.escape(str(imp.get("by", "someone else")))}</b>
and imported on {html.escape(str(imp.get("imported_at", "an unknown date")))}. Nothing will run
until you say so. Read the numbers, especially the last three.</p>
{banner}{note}{err}
<h2>What will happen</h2>
<div class="panel"><table class="kv"><tbody>{rows}</tbody></table></div>
<h2>The config, exactly as it will be used</h2>
<div class="panel"><pre>{html.escape(raw)}</pre></div>
<div class="panel">
  <div class="row" style="grid-template-columns:1fr auto auto; align-items:end">
    <div><label for="who">Your name, for the record</label><input id="who" placeholder="alex"></div>
    <button onclick="ok()">Approve this run</button>
    <a href="/dataset"><button class="ghost" type="button">Not yet</button></a>
  </div>
  <p class="note" style="margin:12px 0 0">Approval is bound to the exact bytes above. Change one
  number afterwards and it voids itself, naming the field that moved. It is a record of what you
  read, not a security control.</p>
</div>
<div id="out"></div>
<script>
async function ok() {{
  const r = await fetch('/api/approve', {{method:'POST', headers:{{'content-type':'application/json'}},
      body: JSON.stringify({{by: document.getElementById('who').value.trim()}})}});
  const j = await r.json();
  document.getElementById('out').innerHTML = j.ok
    ? '<div class="panel"><b class="PASS">Approved.</b> Bound to ' + j.sha.slice(0,16)
      + '.</div><p><a href="/preflight"><button>Next: preflight →</button></a></p>'
    : '<div class="err">' + j.error + '</div>';
}}
</script>"""
    return layout("setup", body, s)


def page_setup(s: Session) -> str:
    if s.config_path.exists():
        st = approval_status(s.config_path)
        if st.blocks_run:
            return page_review(s, st)
    c = s.config
    train = c.get("train", {})
    params = c.get("params", {})
    req = c.get("requirements", {})
    econ = c.get("economics", {})

    def val(x, default=""):
        return html.escape(str(x if x is not None else default))

    body = f"""<h1>2 · Setup</h1>
<p class="lede">The model and the numbers. This writes <span class="mono">mdt.yaml</span>
into the working directory; everything after this reads that file, so you can edit it by
hand instead if you would rather.</p>
<div class="panel">
  <h2 style="margin-top:0">Trainer</h2>
  <div class="row">
    <div><label for="trainer">Trainer (module:Class)</label>
      <input id="trainer" value="{val(train.get('trainer'), 'my_trainer:MyTrainer')}"></div>
    <div><label for="model">Model name or path</label>
      <input id="model" value="{val((c.get('model') or {}).get('name'))}"
             placeholder="org/model, or a local path"></div>
    <div><label for="rev">Revision (a commit, not "main")</label>
      <input id="rev" value="{val((c.get('model') or {}).get('revision'))}"></div>
  </div>
  <h2>Numbers</h2>
  <div class="row">
    <div><label for="steps">Max steps</label><input id="steps" type="number" value="{val(train.get('max_steps'), 400)}"></div>
    <div><label for="batch">Batch size</label><input id="batch" type="number" value="{val(train.get('per_device_batch_size'), 8)}"></div>
    <div><label for="accum">Gradient accumulation</label><input id="accum" type="number" value="{val(train.get('grad_accum'), 1)}"></div>
    <div><label for="lr">Learning rate</label><input id="lr" value="{val(train.get('learning_rate'), '2e-4')}"></div>
    <div><label for="ckpt">Checkpoint every</label><input id="ckpt" type="number" value="{val(train.get('checkpoint_every'), 50)}"></div>
    <div><label for="seed">Seed</label><input id="seed" type="number" value="{val((c.get('run') or {}).get('seed'), 0)}"></div>
  </div>
  <h2>Budget, which the run enforces rather than estimates</h2>
  <div class="row">
    <div><label for="hours">Max hours</label><input id="hours" value="{val(req.get('max_hours'), 4)}"></div>
    <div><label for="cost">Max dollars</label><input id="cost" value="{val(req.get('max_cost_usd'), 20)}"></div>
    <div><label for="rate">GPU $/hour</label><input id="rate" value="{val(econ.get('gpu_hourly_usd'), 2.10)}"></div>
    <div><label for="out">Output directory</label><input id="out" value="{val(train.get('output_dir'), 'runs/exp1')}"></div>
  </div>
  <h2>Anything your trainer reads from <span class="mono">ctx.get(...)</span></h2>
  <div><label for="extra">params, as JSON</label>
    <input id="extra" class="mono" value='{html.escape(json.dumps(params or {"rank": 16}))}'></div>
  <p style="margin-top:16px"><button onclick="save()">Write mdt.yaml</button>
     <span id="saved" class="note"></span></p>
</div>
<div id="preview"></div>
<script>
async function save() {{
  const body = {{
    trainer: v('trainer'), model: v('model'), revision: v('rev'),
    max_steps: +v('steps'), batch: +v('batch'), grad_accum: +v('accum'),
    learning_rate: v('lr'), checkpoint_every: +v('ckpt'), seed: +v('seed'),
    max_hours: v('hours'), max_cost_usd: v('cost'), gpu_hourly_usd: v('rate'),
    output_dir: v('out'), params: v('extra'),
    dataset: {json.dumps(s.dataset.get("path", ""))}
  }};
  const r = await fetch('/api/config', {{method:'POST', headers:{{'content-type':'application/json'}},
                                         body: JSON.stringify(body)}});
  const j = await r.json();
  document.getElementById('saved').textContent = j.ok ? ('wrote ' + j.path) : ('failed: ' + j.error);
  if (j.ok) document.getElementById('preview').innerHTML =
    '<h2>mdt.yaml</h2><div class="panel"><pre>' + esc(j.yaml) + '</pre></div>'
    + '<p><a href="/preflight"><button>Next: preflight →</button></a></p>';
}}
function v(id) {{ return document.getElementById(id).value.trim(); }}
function esc(x) {{ return String(x).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]); }}
</script>"""
    return layout("setup", body, s)


def page_preflight(s: Session) -> str:
    body = """<h1>3 · Preflight</h1>
<p class="lede">The static checks: your data, your config, your machine. Nothing is
launched and no GPU is touched. This is the cheap part that catches the expensive
mistakes.</p>
<div class="panel"><button onclick="gate()">Run the gate</button>
  <span class="note" style="margin-left:10px">reads mdt.yaml from the working directory</span></div>
<div id="out"></div>
<script>
async function gate() {
  const out = document.getElementById('out');
  out.innerHTML = '<div class="panel">Checking…</div>';
  const r = await fetch('/api/gate', {method:'POST'});
  const j = await r.json();
  if (!j.ok) { out.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
  let h = '<h2>' + esc(j.coverage) + '</h2><div class="panel"><table><tbody>';
  for (const c of j.checks) h += '<tr><td class="st ' + c.status + '"><span class="dot"></span>'
    + c.status + '</td><td class="mono">' + esc(c.check_id) + '</td><td>' + esc(c.detail) + '</td></tr>';
  h += '</tbody></table></div>';
  h += '<div class="panel"><b class="' + j.verdict + '">' + j.verdict + '</b> · ' + esc(j.line) + '</div>';
  if (j.verdict !== 'FAIL') h += '<p><a href="/training"><button>Next: train →</button></a></p>';
  out.innerHTML = h;
}
function esc(x) { return String(x).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]); }
</script>"""
    return layout("preflight", body, s)


def page_training(s: Session) -> str:
    body = """<h1>4 · Training</h1>
<p class="lede">The run. mdt drives the steps, writes checkpoints, resumes from one if
the process dies, stops at your budget, and kills it if it hangs.</p>
<div id="hero"></div>
<div class="panel"><button id="go" onclick="start()">Start the run</button>
  <span class="note" style="margin-left:10px" id="hint">the gate runs again first</span></div>
<h2>Log</h2><div class="panel"><pre id="log">not started</pre></div>
<script>
let timer = null;
async function start() {
  document.getElementById('go').disabled = true;
  document.getElementById('hint').textContent = 'running…';
  await fetch('/api/train', {method:'POST'});
  timer = setInterval(poll, 1200); poll();
}
async function poll() {
  const j = await (await fetch('/api/train/status')).json();
  document.getElementById('log').textContent = j.lines.join('\\n') || 'starting…';
  document.getElementById('hero').innerHTML = j.hero || '';
  if (j.done) {
    clearInterval(timer);
    document.getElementById('hint').textContent = j.error ? ('failed: ' + j.error) : 'finished';
    document.getElementById('hero').innerHTML += '<p><a href="/after"><button>See the receipt →</button></a></p>';
  }
}
poll();
</script>"""
    return layout("training", body, s)


def page_after(s: Session) -> str:
    r = s.run_result
    if r is None:
        inner = '<div class="panel note">No run yet. Stage 4 is where that happens.</div>'
    else:
        summ = r.summary()
        rec = r.receipt or {}
        rows = "".join(
            f'<tr><td class="st {f.status}"><span class="dot"></span>{f.status}</td>'
            f'<td class="mono">{html.escape(f.check_id)}</td><td>{html.escape(f.detail)}</td></tr>'
            for f in (r.gate_findings + r.findings)
        )
        dash = f'<p><a href="/dashboard" target="_blank"><button>Open the dashboard</button></a></p>' if r.dashboard_path else ""
        inner = f"""<div class="hero">{stars(9, 30)}{moon_svg(
            (summ['steps_reached'] / summ['target_steps']) if summ.get('target_steps') else 1.0, False)}
  <div><div class="big">{summ['steps_reached']:,}{f" / {summ['target_steps']:,}" if summ.get('target_steps') else ''}</div>
  <p class="note">{summ['wall_s'] / 3600:.2f} h{f" · ${summ['cost_usd']:,.2f}" if summ.get('cost_usd') is not None else ''}
  · receipt <span class="mono">{html.escape(str(rec.get('receipt_id', '?')))}</span></p></div></div>
{dash}
<h2>Every check, from preflight through the run</h2>
<div class="panel"><table><tbody>{rows}</tbody></table></div>
<h2>What now</h2>
<div class="panel note">
  <p><b>Score it on held-out data.</b> Falling loss means the optimizer worked, not that the
  model learned what you wanted. Nothing on this page is evidence of quality.</p>
  <p><b>The receipt is bound to your data, config, code and environment.</b>
  <span class="mono">mdt verify {html.escape(str(r.receipt_path or ''))}</span> re-derives it;
  if anything drifted it says which field.</p>
  <p><b>Checkpoints</b> are in the run directory, newest last.</p>
</div>"""
    return layout("after", f"<h1>5 · After</h1>{inner}", s)


# ---------------------------------------------------------------- config writing
def build_config(body: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    def num(x, default=None):
        try:
            return float(x) if x not in (None, "") else default
        except (TypeError, ValueError):
            return default

    try:
        params = json.loads(body.get("params") or "{}")
        if not isinstance(params, dict):
            params = {}
    except json.JSONDecodeError:
        params = {}

    cfg: dict[str, Any] = {
        "version": 1,
        "train": {
            "trainer": body.get("trainer") or "my_trainer:MyTrainer",
            "max_steps": int(body.get("max_steps") or 400),
            "per_device_batch_size": int(body.get("batch") or 8),
            "grad_accum": int(body.get("grad_accum") or 1),
            "num_devices": 1,
            "checkpoint_every": int(body.get("checkpoint_every") or 50),
            "learning_rate": num(body.get("learning_rate"), 2e-4),
            "output_dir": body.get("output_dir") or "runs/exp1",
        },
        "run": {"max_restarts": 3, "resume": True, "seed": int(body.get("seed") or 0)},
        "requirements": {"min_free_disk_gb": 5},
        "economics": {},
        "params": params,
    }
    if body.get("dataset"):
        cfg["data"] = {"train": body["dataset"]}
    if body.get("model"):
        cfg["model"] = {"name": body["model"], "revision": body.get("revision") or ""}
    for key, target in (("max_hours", "requirements"), ("max_cost_usd", "requirements"),
                        ("gpu_hourly_usd", "economics")):
        v = num(body.get(key))
        if v is not None:
            cfg[target][key] = v
    return cfg


def write_config(cfg: dict[str, Any], path: Path) -> str:
    try:
        import yaml
        text = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    except ImportError:
        text = json.dumps(cfg, indent=2)
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- the server
class Handler(BaseHTTPRequestHandler):
    server_version = f"mdt/{__version__}"
    # HTTP/1.0, one connection per request. Every page inlines its font, styles
    # and script, so there are no subresources for keep-alive to save, and a
    # persistent connection on a threaded server is a way to hang instead.
    _body: Optional[bytes] = None

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        pass

    # ---- helpers
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def html(self, text: str, code: int = 200) -> None:
        self._send(code, text.encode("utf-8"), "text/html; charset=utf-8")

    def json_out(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json")

    def drain(self) -> bytes:
        """Read the whole request body, always, even for routes that ignore it.

        Leaving bytes unread and then closing the connection makes the OS answer
        the client with a reset instead of the response: on Windows that is
        WinError 10054, and it looks like the server crashed. It did not; it was
        rude. Read first, then answer."""
        if self._body is None:
            n = int(self.headers.get("content-length") or 0)
            self._body = self.rfile.read(n) if n > 0 else b""
        return self._body

    def read_json(self) -> dict[str, Any]:
        raw = self.drain()
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    # ---- routes
    @property
    def session(self) -> "Session":
        s = getattr(self.server, "session", None) or SESSION
        if s is None:
            raise RuntimeError("no session; start the app with serve()")
        return s

    def do_GET(self) -> None:  # noqa: N802
        """A page that raises must still answer. Without this the exception
        escapes to socketserver, the socket closes with nothing written, and the
        browser reports a connection reset, which looks like the server died."""
        try:
            self._get()
        except Exception as exc:
            traceback.print_exc()
            self.html(
                "<!doctype html><meta charset=utf-8><title>error</title>"
                f"<pre style='font:14px monospace;padding:24px;white-space:pre-wrap'>"
                f"{html.escape(traceback.format_exc())}</pre>", 500)

    def _get(self) -> None:
        self.drain()
        s = self.session
        path = urlparse(self.path).path
        if path == "/":
            # content-length matters even with no body: under keep-alive the
            # client waits for one it was never told the size of.
            self.send_response(302)
            self.send_header("location", "/dataset")
            self.send_header("content-length", "0")
            self.end_headers()
            return
        pages = {"/dataset": page_dataset, "/setup": page_setup, "/preflight": page_preflight,
                 "/training": page_training, "/after": page_after}
        if path in pages:
            return self.html(pages[path](s))
        if path == "/assets/base.css":
            # Served once and cached, rather than inlined into every page. The
            # standalone dashboard has no choice but to embed it; an app does,
            # and 39 KB of base64 on every request is 39 KB it does not need.
            body = base_css().encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "text/css; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/train/status":
            return self.json_out(self.train_status(s))
        if path == "/dashboard":
            r = s.run_result
            if r is not None and r.dashboard_path and Path(r.dashboard_path).exists():
                return self.html(Path(r.dashboard_path).read_text(encoding="utf-8"))
            return self.html(layout("after", "<h1>No dashboard yet</h1>", s), 404)
        self.html(layout("dataset", "<h1>Not found</h1>", s), 404)

    def do_POST(self) -> None:  # noqa: N802
        s = self.session
        path = urlparse(self.path).path
        self.drain()               # before anything can return early
        try:
            if path == "/api/dataset":
                body = self.read_json()
                p = Path(str(body.get("path", "")).strip())
                if not p.is_absolute():
                    p = s.work_dir / p
                info = read_rows(p)
                if info.get("ok"):
                    info["checks"] = quick_checks(info, p)
                    s.dataset = info
                return self.json_out(info)

            if path == "/api/config":
                body = self.read_json()
                cfg = build_config(body, s.work_dir)
                text = write_config(cfg, s.config_path)
                s.config = cfg
                return self.json_out({"ok": True, "path": str(s.config_path), "yaml": text})

            if path == "/api/approve":
                if not s.config_path.exists():
                    return self.json_out({"ok": False, "error": "no config to approve"}, 400)
                from .config import ConfigError, load_config
                try:
                    cfg = load_config(s.config_path)
                except ConfigError as exc:
                    return self.json_out({"ok": False, "error": str(exc)}, 400)
                rec = approve(s.config_path, by=(self.read_json().get("by") or ""),
                              shown=summarise(cfg))
                return self.json_out({"ok": True, "sha": rec["config_sha256"]})

            if path == "/api/gate":
                return self.json_out(self.run_gate(s))

            if path == "/api/train":
                return self.json_out(self.start_run(s))
        except Exception as exc:  # a stack trace belongs in the response, not the void
            traceback.print_exc()
            return self.json_out({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
        self.json_out({"ok": False, "error": "no such route"}, 404)

    # ---- actions
    def run_gate(self, s: Session) -> dict[str, Any]:
        from .config import ConfigError, load_config
        from .findings import coverage, verdict
        from .gate import run_plan
        from .report import VERDICT_LINE

        if not s.config_path.exists():
            return {"ok": False, "error": f"no config at {s.config_path}; stage 2 writes it"}
        try:
            cfg = load_config(s.config_path)
        except ConfigError as exc:
            return {"ok": False, "error": str(exc)}
        findings = run_plan(cfg)
        cov = coverage(findings)
        v = verdict(findings)
        s.gate = {"verdict": v, "checks": [f.to_dict() for f in findings]}
        return {
            "ok": True, "verdict": v, "line": VERDICT_LINE[v],
            "coverage": (f"{cov['total']} checks, {cov['applicable']} applicable: {cov['pass']} pass, "
                         f"{cov['warn']} warn, {cov['fail']} fail; {cov['not_applicable']} n/a, "
                         f"{cov['unavailable']} unavailable"),
            "checks": [f.to_dict() for f in findings],
        }

    def start_run(self, s: Session) -> dict[str, Any]:
        from .config import load_config
        from .run import run_training

        if s.run_thread is not None and s.run_thread.is_alive():
            return {"ok": False, "error": "a run is already going"}
        if not s.config_path.exists():
            return {"ok": False, "error": f"no config at {s.config_path}"}

        s.run_lines, s.run_result, s.run_error = [], None, None

        def work() -> None:
            try:
                cfg = load_config(s.config_path)
                s.run_result = run_training(cfg, with_gate=True, on_line=s.run_lines.append)
            except Exception as exc:
                traceback.print_exc()
                s.run_error = f"{type(exc).__name__}: {exc}"

        s.run_thread = threading.Thread(target=work, daemon=True)
        s.run_thread.start()
        return {"ok": True}

    def train_status(self, s: Session) -> dict[str, Any]:
        alive = s.run_thread is not None and s.run_thread.is_alive()
        r = s.run_result
        hero = ""
        if r is not None or alive:
            done = getattr(r, "steps_done", 0) if r else 0
            target = getattr(r, "target_steps", None) if r else None
            # while the thread runs the result object does not exist yet, so read
            # the progress the supervisor has been printing instead of guessing
            for line in reversed(s.run_lines):
                if "step " in line and "/" in line:
                    try:
                        frag = line.split("step ", 1)[1].split()[0]
                        a, _, b = frag.partition("/")
                        done = int(a.replace(",", ""))
                        target = int(b.replace(",", "")) or target
                    except (ValueError, IndexError):
                        pass
                    break
            pct = (done / target) if target else 0.0
            hero = (f'<div class="hero">{stars(5, 24)}{moon_svg(pct, alive)}'
                    f'<div><div class="big">{done:,}{f" / {target:,}" if target else ""}</div>'
                    f'<p class="note">{"running" if alive else "finished"}</p>'
                    f'{f"<div class=bar><span style=width:{min(100.0, pct * 100):.1f}%></span></div>" if target else ""}'
                    f"</div></div>")
        return {"lines": s.run_lines[-40:], "done": not alive and (r is not None or s.run_error is not None),
                "error": s.run_error, "hero": hero}


def serve(work_dir: Path, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    global SESSION
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    SESSION = Session(work_dir=work_dir)
    if SESSION.config_path.exists():
        try:
            import yaml
            SESSION.config = yaml.safe_load(SESSION.config_path.read_text(encoding="utf-8")) or {}
        except Exception:
            pass

    httpd = App((HOST, port), Handler, SESSION)
    url = f"http://{HOST}:{port}/"
    print(f"moons-dont-talk v{__version__}")
    print(f"  working directory: {work_dir}")
    print(f"  serving on {url}  (this address only; nothing is uploaded anywhere)")
    print("  ctrl-c to stop")
    if open_browser:
        import webbrowser
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
