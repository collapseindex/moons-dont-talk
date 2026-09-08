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
import copy
import json
import threading
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from . import __version__
from .config import TARGET_LOCAL, TARGETS
from .ui_style import APP_CSS, THEME_INIT, THEME_SCRIPT
from .pixel_art import feature_scene, pixel_scene, scene_card
from .pages_guide import FOOTER_SCRIPT, footer
from .pages_setup import HELP_SCRIPT, setup_form
from .pages_workflow import AFTER_EMPTY, PREFLIGHT_INTRO, TRAINING_INTRO, TRAINING_SCRIPT
from .approval import APPROVED, approve, status as approval_status, summarise
from .data import apply_edits, dinostomp_available, hf_fetch, hf_splits, stomp
from .theme import base_css, moon_svg, stars

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PREVIEW_ROWS = 25
MAX_SCAN_BYTES = 64 * 1024 * 1024      # do not read a 40 GB file to count its rows
# A column with more distinct values than this is an identifier or free text, not
# a class, and a bar chart of 8,000 bars tells nobody anything.
MAX_CLASSES = 60
CLASS_HINTS = ("label", "class", "category", "target", "kind", "type", "source",
               "species", "split", "lang", "language", "intent", "sentiment", "answer")

#: The permanent record of one model, in five categories. Not a wizard: there
#: is no step 4 of 5, no order to march through, and nothing is locked until
#: something earlier is finished. By the time somebody opens this app the run
#: has usually been prepared by an agent, and what they want is the record.
#: See docs/RESPEC.md.
STAGES = [
    ("plan", "Plan", "the data, the model, the numbers, the machine"),
    ("preflight", "Preflight", "what was proved, and what could not be"),
    ("run", "Run", "what happened, as it happened"),
    ("result", "Result", "whether it actually worked"),
]

#: The names these categories had while the app was a wizard, plus Data, which
#: is a square on Plan now: the dataset and the config arrive together as one
#: job, and the record model already made a dataset snapshot part of a run
#: rather than a sibling of one. Kept so a saved link still lands somewhere.
RENAMED = {"dataset": "plan", "data": "plan", "setup": "plan",
           "training": "run", "after": "result"}

#: Not a stage. The five above are one job start to finish; this is every job
#: you have run here, which is a different question and belongs off the path.
SIDE_PAGES = [("models", "Models", "everything you have trained here"),
              ("guide", "Guide", "what this is and how it works")]


# ---------------------------------------------------------------- state
@dataclass
class Session:
    """What the app knows. Everything durable is the config file on disk; this
    is the working copy plus whatever the last action found."""

    work_dir: Path
    dataset: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    gate: Optional[dict[str, Any]] = None
    gate_thread: Optional[threading.Thread] = None
    gate_lines: list[str] = field(default_factory=list)
    run_thread: Optional[threading.Thread] = None
    stop_flag: bool = False
    run_result: Any = None
    run_lines: list[str] = field(default_factory=list)
    run_events: list[Any] = field(default_factory=list)
    run_error: Optional[str] = None

    @property
    def config_path(self) -> Path:
        return self.work_dir / "mdt.yaml"

    def recorded(self, name: str) -> bool:
        """Whether this category has anything in it yet.

        This is a fact about the record, not a permission. Every category is
        reachable at any time: an empty one says what would fill it, which is
        more use than a locked one saying to come back later.
        """
        if name == "plan":
            # Both halves: something to train on, and a config nobody has to
            # approve before it can run.
            if not self.dataset.get("ok") or not self.config_path.exists():
                return False
            return not approval_status(self.config_path).blocks_run
        if name == "preflight":
            return bool(self.gate and self.gate.get("ok") and self.gate.get("verdict") != "FAIL")
        if name in ("run", "result"):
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


def find_trainers(work_dir: Path) -> list[dict[str, str]]:
    """Every Trainer subclass in this directory, found by reading the files.

    Parsed with `ast`, never imported. Importing a module to see what is in it
    runs it, and "what trainers are here" is not worth executing arbitrary code
    for. dinostomp makes the same refusal with its --trust-code flag.

    Subclass chains inside a file are followed, because a trainer that extends
    another trainer is ordinary; chains across files are not, because resolving
    those means resolving imports, which means running them."""
    import ast

    found: list[dict[str, str]] = []
    for py in sorted(work_dir.glob("*.py")):
        if py.name.startswith("_"):
            continue
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
        except (OSError, SyntaxError):
            continue

        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]

        def base_names(node: ast.ClassDef) -> set[str]:
            out = set()
            for b in node.bases:
                if isinstance(b, ast.Name):
                    out.add(b.id)
                elif isinstance(b, ast.Attribute):
                    out.add(b.attr)
            return out

        # start from the framework names, then keep absorbing anything that
        # inherits from something already in the set
        trainer_names = {"Trainer", "Recipe"}
        changed = True
        while changed:
            changed = False
            for node in classes:
                if node.name not in trainer_names and (base_names(node) & trainer_names):
                    trainer_names.add(node.name)
                    changed = True

        for node in classes:
            if not (base_names(node) & trainer_names):
                continue
            doc = ast.get_docstring(node) or ""
            found.append({
                "spec": f"{py.stem}:{node.name}",
                "file": py.name,
                "name": node.name,
                "doc": doc.strip().split(chr(10))[0][:120],
                "methods": ", ".join(sorted(
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                )),
            })
    return found


def checkpoints_on_disk(cfg: Any) -> list[dict[str, Any]]:
    """What is actually saved, read from the directory rather than from a log."""
    from .run import STATE_FILE

    try:
        ckpt_dir = Path(cfg.run.checkpoint_dir) if cfg.run.checkpoint_dir else cfg.mdt_dir / "run" / "ckpt"
        if not ckpt_dir.is_absolute():
            ckpt_dir = cfg.base_dir / ckpt_dir
    except Exception:
        return []
    if not ckpt_dir.exists():
        return []
    out = []
    for p in sorted(ckpt_dir.iterdir()):
        if not p.is_dir() or not p.name.startswith("step-"):
            continue
        try:
            step = int(p.name[5:])
        except ValueError:
            continue
        files = [f for f in p.iterdir() if f.is_file()]
        complete = (p / STATE_FILE).exists()
        out.append({
            "step": step, "name": p.name, "path": str(p), "complete": complete,
            "bytes": sum(f.stat().st_size for f in files),
            "files": ", ".join(sorted(f.name for f in files if not f.name.startswith("."))),
        })
    out.sort(key=lambda d: d["step"])
    return out


# ---------------------------------------------------------------- pages
def layout(active: str, body: str, session: Optional[Session]) -> str:
    nav = []
    for slug, title, blurb in STAGES:
        # A filled mark means this category holds something. It is not a step
        # counter and not a permission: every entry is a live link always.
        held = session.recorded(slug) if session else False
        cls = " active" if slug == active else ""
        cls += " done" if held else ""
        mark = ('<span class="tick" title="recorded">&#10003;</span>' if held
                else '<span class="num" aria-hidden="true"></span>')
        current = ' aria-current="page"' if slug == active else ""
        nav.append(
            f'<a class="step{cls}"{current} href="/{slug}">{mark}'
            f'<span class="lbl"><b>{html.escape(title)}</b>'
            f'<em>{html.escape(blurb)}</em></span></a>'
        )
    side = "".join(
        f'<a class="step side{" active" if slug == active else ""}"'
        f' aria-current="{"page" if slug == active else "false"}" href="/{slug}">'
        f'<span class="num">&#9673;</span><span class="lbl"><b>{html.escape(title)}</b>'
        f"<em>{html.escape(blurb)}</em></span></a>"
        for slug, title, blurb in SIDE_PAGES
    )
    from .pages_dataset import CSS as DATASET_CSS
    where = session.work_dir if session else Path(".")
    titles = dict((slug, title) for slug, title, _ in [*STAGES, *SIDE_PAGES])
    stage_label = titles.get(active, active.title())
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(active.title())} · moons dont talk</title>
<script>{THEME_INIT}</script>
<link rel="stylesheet" href="/assets/base.css">
<style>{APP_CSS}
{DATASET_CSS}</style></head><body>
<a class="skip-link" href="#workspace-main">Skip to workspace</a>
<aside>
  {stars(3, 26)}
  <div class="brand">{pixel_scene("brand")}
    <div><b>moons dont talk</b><em>Moons don't talk. Receipts do.</em></div></div>
  <div class="nav-label">This model</div>
  <nav aria-label="Record">
  {"".join(nav)}
  </nav>
  <div class="sep"></div>
  <div class="nav-label">Your work</div>
  {side}
  <div class="foot"><span class="local-dot" aria-hidden="true"></span> Local workspace
    <p>Files stay on this machine.</p><span class="version">v{__version__}</span></div>
</aside>
<div class="workspace">
  <header class="workspace-bar">
    <div class="workspace-name"><span class="workspace-label">Workspace</span>
      <b title="{html.escape(str(where))}">{html.escape('moons dont talk' if where.name == 'moons-dont-talk' else (where.name or 'Current directory'))}</b></div>
    <div class="appearance"><label for="appearance">Appearance</label>
      <select id="appearance" aria-label="Appearance">
        <option value="system">System</option><option value="dark">Dark</option>
        <option value="light">Light</option>
      </select></div>
  </header>
  <main id="workspace-main" tabindex="-1">
    <div class="eyebrow">{stage_label}</div>{body}
    {footer()}
  </main>
</div>
<script>{THEME_SCRIPT}</script>
<script>{FOOTER_SCRIPT}</script>
<script>
// Controls say what they do with data-fn / data-go and this dispatches them.
// Nothing writes JavaScript inside an HTML attribute: that is how a quote once
// collapsed inside a Python string and stopped every button on a page working.
document.addEventListener('click', function (ev) {{
  var el = ev.target.closest('[data-go],[data-fn]');
  if (!el) return;
  if (el.dataset.go) {{ ev.preventDefault(); location.href = el.dataset.go; return; }}
  var fn = window[el.dataset.fn];
  if (typeof fn === 'function') {{ ev.preventDefault(); fn(el.dataset.arg); }}
}});
document.addEventListener('change', function (ev) {{
  var el = ev.target;
  if (!el.dataset || !el.dataset.fnChange) return;
  var fn = window[el.dataset.fnChange];
  if (typeof fn === 'function') fn(el.value);
}});
</script>
</body></html>"""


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

    body = f"""<span class="flight-tag">NEEDS REVIEW</span><h1>Plan</h1>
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
    <button data-fn="ok">Approve this run</button>
    <a href="/plan"><button class="ghost" type="button">Not yet</button></a>
  </div>
  <p class="note" style="margin:12px 0 0">Approval is bound to the exact bytes above. Change one
  number afterwards and it voids itself, naming the field that moved. It is a record of what you
  read, not a security control.</p>
</div>
<div id="out"></div>
<script>
window.ok = async function () {{
  const r = await fetch('/api/approve', {{method:'POST', headers:{{'content-type':'application/json'}},
      body: JSON.stringify({{by: document.getElementById('who').value.trim()}})}});
  const j = await r.json();
  document.getElementById('out').innerHTML = j.ok
    ? '<div class="panel"><b class="PASS">Approved.</b> Bound to ' + j.sha.slice(0,16)
      + '.</div><p><a href="/preflight"><button>Next: preflight →</button></a></p>'
    : '<div class="err">' + j.error + '</div>';
}}
</script>"""
    return layout("plan", body, s)


def page_plan(s: Session) -> str:
    if s.config_path.exists():
        st = approval_status(s.config_path)
        if st.blocks_run:
            return page_review(s, st)
    c = s.config
    train = c.get("train", {})

    def val(x, default=""):
        return html.escape(str(x if x is not None else default))

    found = find_trainers(s.work_dir)
    if found:
        custom = bool(train.get("trainer") and train["trainer"] not in {f["spec"] for f in found})
        opts = "".join(
            f'<option value="{html.escape(f["spec"])}"'
            f'{" selected" if f["spec"] == train.get("trainer") else ""}>'
            f'{html.escape(f["spec"])}{" · " + html.escape(f["doc"]) if f["doc"] else ""}</option>'
            for f in found
        )
        trainer_field = (
            f'<select id="trainer">{opts}'
            f'<option value="__other__"{" selected" if custom else ""}>Custom trainer…</option></select>'
            f'<input id="trainer_other" aria-label="Custom trainer module and class" '
            f'aria-describedby="help-trainer" style="margin-top:8px;display:{"block" if custom else "none"}" '
            f'value="{val(train.get("trainer")) if custom else ""}" placeholder="module:Class">'
        )
        found_note = (f'<p class="note">Found by reading the files, not by importing them: '
                      f'{len(found)} trainer(s). Listing what is here should not run it.</p>')
    else:
        trainer_field = (f'<input id="trainer" value="{val(train.get("trainer"), "")}" '
                         f'placeholder="my_trainer:MyTrainer">')
        found_note = ('<p class="note">No <span class="mono">Trainer</span> subclass found in this '
                      'directory. Write one (five methods) or point at a module elsewhere.</p>')

    ds = s.dataset.get("path") or (c.get("data") or {}).get("train") or ""
    ds_note = (f'<p class="note">Training data: <span class="mono">{html.escape(str(ds))}</span>'
               + (f' · {s.dataset["rows_seen"]:,} rows' if s.dataset.get("rows_seen") else "")
               + "</p>") if ds else (
        '<p class="note">No dataset chosen yet. Stage 1 picks one; the gate checks whatever is '
        "named here.</p>")

    model_name = (c.get("model") or {}).get("name") or ""
    source = "hf"
    if model_name and ("/" not in model_name or Path(model_name).exists()):
        source = "local"

    # Counting is cheap and local; a page that shows the number cannot be wrong
    # about it in the way a page that asks you to remember it can.
    from .checks.env import detect_gpus
    seen, _how = detect_gpus()

    from . import pages_dataset as pd

    dino_ok, dino_note = dinostomp_available()
    body = setup_form(c, trainer_field, found_note, ds_note, source, seen,
                      pd.data_card(s.dataset, dino_ok, dino_note)) + pd.DETAIL + f"""
<script>
window.srcChanged = function () {{
  const src = v('msource');
  const lbl = document.getElementById('mlabel');
  const inp = document.getElementById('model');
  lbl.textContent = {{hf:'Repo id', local:'Path', api:'Endpoint', none:'Not used'}}[src];
  // no literal URL here: the app asserts it renders none, and a placeholder
  // that looks like one is indistinguishable from a real reference in a grep
  inp.placeholder = {{hf:'org/model', local:'/models/mine', api:'your endpoint', none:''}}[src];
  inp.disabled = (src === 'none');
  document.getElementById('rev').disabled = (src !== 'hf');
}}
function trainerSpec() {{
  const el = document.getElementById('trainer');
  if (el && el.tagName === 'SELECT' && el.value === '__other__')
    return document.getElementById('trainer_other').value.trim();
  return el ? el.value.trim() : '';
}}
window.save = async function () {{
  const body = {{
    trainer: trainerSpec(), model: v('model'), revision: v('rev'),
    max_steps: +v('steps'), batch: +v('batch'), grad_accum: +v('accum'),
    learning_rate: v('lr'), checkpoint_every: +v('ckpt'), seed: +v('seed'),
    max_hours: v('hours'), max_cost_usd: v('cost'), gpu_hourly_usd: v('rate'),
    devices: +v('devices'), target: v('target'), device_name: v('device_name'),
    output_dir: v('output_dir'), params: v('extra'),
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
function v(id) {{ const e = document.getElementById(id); return e ? e.value.trim() : ''; }}
(function () {{
  const el = document.getElementById('trainer');
  if (el && el.tagName === 'SELECT') el.onchange = () => {{
    document.getElementById('trainer_other').style.display =
      el.value === '__other__' ? 'block' : 'none';
  }};
  srcChanged();
}})();
function esc(x) {{ return String(x).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]); }}
</script>"""
    # The dataset script drives the Data square and everything under it: the
    # drop box, the picker, the Hugging Face pane, the row editor, the battery.
    autoload = str(s.dataset.get("path", "")) if s.dataset.get("ok") else ""
    battery = ('<button class="ghost" data-act="battery">Run the full battery</button>'
               f'<span class="note" style="margin-left:10px">{html.escape(dino_note)}</span>'
               if dino_ok else f'<span class="note">{html.escape(dino_note)}</span>')
    return layout("plan", body
                  + "<script>" + HELP_SCRIPT + "</script>"
                  + f"<script>{pd.script(battery, autoload, pd.data_card({}, dino_ok, dino_note))}</script>",
                  s)


#: Every phase a finding can carry, in the order the gate works through them.
#: The Preflight page groups by this, so a phase missing here is a check that
#: ran and produced a finding nobody ever sees. test_pages guards it.
PHASE_TITLES = {
    "plan": "Your data, your config, your machine",
    "memory": "What fits on this machine",
    "canary": "A short real run",
    "checkpoint": "Proving the checkpoint",
    "economics": "What it will cost",
    "run": "The run",
}


#: Words for what an event is, in the timeline. A note is a thing that happened,
#: a warning is a thing the supervisor had to work around, and a failure is the
#: reason something stopped.
EVENT_WORDS = {"note": "", "warn": "worked around", "fail": "stopped it"}


def _clock(seconds: float) -> str:
    """Elapsed time as mm:ss, or h:mm:ss once a run is long enough to need it."""
    total = int(seconds)
    h, rest = divmod(total, 3600)
    m, sec = divmod(rest, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def event_timeline(events: list[dict[str, Any]], empty: str) -> str:
    """The run as a list of decisions, each opening onto what it was based on.

    Every line here was already a decision the supervisor made for a stated
    reason. They were printed and scrolled away, and the numbers behind them
    were never written down at all.
    """
    if not events:
        return f'<div class="panel note">{html.escape(empty)}</div>'

    rows = []
    for e in events:
        level = str(e.get("level") or "note")
        level = level if level in EVENT_WORDS else "note"
        step = e.get("step")
        at = _clock(float(e.get("at_s") or 0.0))
        where = f'<span class="ev-step">step {step:,}</span>' if isinstance(step, int) else ""
        evidence = e.get("evidence") or {}
        facts = "".join(
            f'<tr><td class="k">{html.escape(str(k))}</td>'
            f'<td class="mono">{html.escape("null" if v is None else str(v))}</td></tr>'
            for k, v in evidence.items()
        )
        body = (f'<table class="kv"><tbody>{facts}</tbody></table>' if facts
                else '<p class="note">Nothing else was recorded.</p>')
        rows.append(
            f'<details class="ev ev-{level}">'
            f'<summary><span class="ev-at mono">{at}</span>'
            f'<span class="ev-dot" aria-hidden="true"></span>'
            f'<span class="ev-what">{html.escape(str(e.get("summary") or e.get("kind") or ""))}</span>'
            f'{where}<span class="ev-kind mono">{html.escape(str(e.get("kind") or ""))}</span>'
            f'</summary><div class="ev-body">{body}</div></details>'
        )
    return f'<div class="timeline">{"".join(rows)}</div>'


def page_preflight(s: Session) -> str:
    body = PREFLIGHT_INTRO + """
<script>
let poll = null;
window.gate = async function (arg) {
  const full = (arg === 'full');
  document.getElementById('hint').textContent = full
    ? 'launching your trainer for a few steps…' : 'checking…';
  document.getElementById('out').innerHTML = '<div class="panel">Working…</div>';
  await fetch('/api/gate', {method:'POST', headers:{'content-type':'application/json'},
                            body: JSON.stringify({full: !!full})});
  poll = setInterval(check, 900); check();
}
async function check() {
  const j = await (await fetch('/api/gate/status')).json();
  if (j.lines && j.lines.length)
    document.getElementById('hint').textContent = j.lines[j.lines.length - 1];
  if (!j.done) return;
  clearInterval(poll);
  const out = document.getElementById('out');
  if (!j.ok) { out.innerHTML = '<div class="err">' + esc(j.error) + '</div>';
               document.getElementById('hint').textContent = 'failed'; return; }
  document.getElementById('hint').textContent = j.full ? 'full gate finished' : 'quick pass finished';
  let h = '<h2>' + esc(j.coverage) + '</h2>';
  for (const ph of j.phases) {
    h += '<h3>' + esc(ph.title) + '</h3><div class="panel"><table><tbody>';
    for (const c of ph.checks) h += '<tr><td class="st ' + c.status + '"><span class="dot"></span>'
      + c.status + '</td><td class="mono">' + esc(c.check_id) + '</td><td>' + esc(c.detail) + '</td></tr>';
    h += '</tbody></table></div>';
  }
  h += '<div class="panel"><b class="' + j.verdict + '">' + j.verdict + '</b> &middot; ' + esc(j.line);
  if (j.receipt) h += '<br><span class="note">receipt <span class="mono">' + esc(j.receipt)
    + '</span> &middot; bound to your data, config, code and environment</span>';
  h += '</div>';
  if (j.verdict !== 'FAIL') h += '<p><a href="/run"><button>Next: train &rarr;</button></a></p>';
  else h += '<p class="note">Fix the FAIL rows and run the check again before starting training.</p>';
  out.innerHTML = h;
}
function esc(x) { return String(x).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]); }
</script>"""
    return layout("preflight", body, s)


def page_run(s: Session) -> str:
    return layout("run", TRAINING_INTRO + "<script>" + TRAINING_SCRIPT + "</script>", s)


def page_result(s: Session) -> str:
    r = s.run_result
    if r is None:
        return layout("result", AFTER_EMPTY, s)

    summ = r.summary()
    rec = r.receipt or {}
    findings = r.gate_findings + r.findings
    failed = [f for f in findings if f.status == "FAIL"]
    warned = [f for f in findings if f.status == "WARN"]

    rows = "".join(
        f'<tr><td class="st {f.status}"><span class="dot"></span>{f.status}</td>'
        f'<td class="mono">{html.escape(f.check_id)}</td><td>{html.escape(f.detail)}</td></tr>'
        for f in findings
    )

    # what it cost, as three numbers rather than a sentence
    hours = summ["wall_s"] / 3600
    per_step = (summ["wall_s"] / summ["steps_reached"]) if summ["steps_reached"] else 0.0
    cost = summ.get("cost_usd")
    econ = "".join([
        f'<div><label>Wall time</label><div class="big" style="font-size:22px">{hours:.2f} h</div></div>',
        f'<div><label>Per step</label><div class="big" style="font-size:22px">{per_step:.2f} s</div></div>',
        (f'<div><label>Cost</label><div class="big" style="font-size:22px">${cost:,.2f}</div></div>'
         if cost is not None else
         '<div><label>Cost</label><div class="big" style="font-size:22px">NOT ESTIMATED</div>'
         '<span class="note">no economics.gpu_hourly_usd was given</span></div>'),
        f'<div><label>Attempts</label><div class="big" style="font-size:22px">{len(r.attempts)}</div>'
        + (f'<span class="note">{len(r.attempts) - 1} restart(s)</span>' if len(r.attempts) > 1 else "")
        + "</div>",
    ])

    # checkpoints, read off the disk
    ck_html = ""
    try:
        from .config import load_config
        cks = checkpoints_on_disk(load_config(s.config_path))
    except Exception:
        cks = []
    if cks:
        crows = "".join(
            f'<tr><td class="mono">{c["name"]}</td><td>{c["bytes"] / 1e6:.1f} MB</td>'
            f'<td class="mono">{html.escape(c["files"])}</td>'
            f'<td class="st {"PASS" if c["complete"] else "WARN"}"><span class="dot"></span>'
            f'{"complete" if c["complete"] else "unfinished"}</td></tr>'
            for c in cks
        )
        total = sum(c["bytes"] for c in cks) / 1e6
        ck_html = (
            f"<h2>Checkpoints ({len(cks)}, {total:.1f} MB)</h2><div class=\"panel\">"
            f"<table><thead><tr><th>step</th><th>size</th><th>files</th><th></th></tr></thead>"
            f"<tbody>{crows}</tbody></table>"
            f'<p class="note">The newest complete one is what a resume would use. '
            f'"unfinished" means the state file is missing, so that save did not complete '
            f"and mdt will skip it.</p></div>"
        )

    verdict_line = (
        f'<b class="FAIL">{len(failed)} check(s) failed.</b> The run is on the record either way.'
        if failed else
        f'<b class="WARN">{len(warned)} warning(s).</b> Read them before trusting the result.'
        if warned else
        '<b class="PASS">Everything passed.</b> Which is a statement about the run, not the model.'
    )

    dash = ('<a href="/dashboard" target="_blank"><button>Open the dashboard</button></a>'
            if r.dashboard_path else "")
    # The receipt keeps the events, so this reads the same after a restart of
    # the app as it did while the run was going.
    timeline = event_timeline(
        summ.get("events") or [],
        "This run predates the timeline, so its decisions were only ever logged.",
    )

    inner = scene_card("after", "Every run leaves a receipt.", "Inspect the outcome. Keep the evidence.") + f"""<div class="hero">{stars(9, 30)}{moon_svg(
        (summ["steps_reached"] / summ["target_steps"]) if summ.get("target_steps") else 1.0, False)}
  <div><div class="big">{summ["steps_reached"]:,}{f' / {summ["target_steps"]:,}' if summ.get("target_steps") else ""}
    <span style="font-size:14px;color:var(--ink3)">steps</span></div>
    <p class="note">{verdict_line}</p></div></div>

<h2>The run in numbers</h2><div class="after-metrics">{econ}</div>

<h2>Your receipt</h2>
<div class="panel receipt-panel">
  <p>Receipt <span class="mono">{html.escape(str(rec.get("receipt_id", "none")))}</span>,
  bound to your data, config, code and environment.
  {"Verifying re-derives all four and reports which one moved." if rec else ""}</p>
  <p>{dash}
  <button class="ghost" data-fn="verify" style="margin-left:8px">Verify the receipt</button></p>
  <div id="ver"></div>
</div>

{ck_html}

<h2>What the supervisor did, and why</h2>
{timeline}

<h2>Every check, from preflight through the run</h2>
<div class="panel"><table><tbody>{rows}</tbody></table></div>

<h2>Where to go next</h2>
<div class="after-next note">
  <p><b>Score it on held-out data.</b> Falling loss means the optimizer worked, not that the
  model learned what you wanted. Nothing on this page is evidence of quality, and the receipt
  does not claim to be.</p>
  <p><b>The checkpoint is the artifact.</b> The newest complete one above is what you serve or
  evaluate; the dashboard and the receipt describe how it came to exist.</p>
  <p><b>If you change anything and run again</b>, the new receipt will disagree with this one
  field by field, which is the point of having them.</p>
</div>
<script>
window.verify = async function () {{
  const out = document.getElementById('ver');
  out.innerHTML = '<p class="note">re-deriving…</p>';
  const j = await (await fetch('/api/verify', {{method:'POST'}})).json();
  if (!j.ok) {{ out.innerHTML = '<div class="err">' + j.error + '</div>'; return; }}
  let cls = j.status === 'VALID' ? 'PASS' : (j.status === 'STALE' ? 'WARN' : 'FAIL');
  let h = '<p><b class="' + cls + '">' + j.status + '</b> &middot; ' + j.tail + '</p>';
  if (j.reasons.length) {{
    h += '<ul class="note">';
    for (const r of j.reasons) h += '<li>' + r + '</li>';
    h += '</ul>';
  }}
  out.innerHTML = h;
}}
</script>"""
    return layout("result", '<h1>Result</h1>'
                  '<p class="lede">Whether it actually worked: what happened, what it cost, '
                  'and the evidence to check both.</p>'
                  + '<div class="after-report">' + inner + "</div>", s)


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def page_guide(s: Session) -> str:
    """What this is, for somebody who did not build it."""
    from .pages_guide import page

    return layout("guide", page(), s)


def page_models(s: Session) -> str:
    """Everything trained in this directory, read back off the receipts."""
    from .registry import metric_names, scan

    models = scan(s.work_dir)
    if not models:
        body = ('<h1>Models</h1><p class="lede">Your runs leave a trail. Find the models, '
                'checkpoints, and receipts behind them here.</p>'
                '<section class="after-empty models-empty">' + feature_scene("library")
                + '<span class="flight-tag">A LITTLE SPACE FOR YOUR NEXT BIG IDEA</span>'
                '<h2>Your model collection starts with a run.</h2>'
                '<p>No run receipts in this workspace yet. Once a training run writes one, '
                'it appears here. A preflight check alone does not create a trained model.</p>'
                '<a class="workflow-link" href="/plan">Set up a run →</a>'
                '<a href="/run">Go to Training</a></section>')
        return layout("models", body, s)

    from .registry import families

    cols = metric_names(models)[:3]
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    grouped = families(models)
    span = 9 + len(cols)

    rows = []
    for family, group in grouped.items():
        if len(grouped) > 1 or len(group) > 1:
            versions = ", ".join(m.version for m in group if m.version)
            rows.append(
                f'<tr class="family"><td colspan="{span}"><b>{html.escape(family)}</b>'
                f'<span class="note"> {len(group)} run(s)'
                + (f" &middot; {html.escape(versions)}" if versions else "")
                + "</span></td></tr>"
            )
        rows.extend(_model_row(m, cols) for m in group)

    body = _models_body(models, cols, head, rows)
    return layout("models", body.replace("</p>", "</p>" + scene_card(
        "library", "Your model shelf.", "Runs, weights, and the records behind them."), 1), s)


def _model_row(m: Any, cols: list[str]) -> str:
    """One run, as a row. A version name is what a person called it, so it wins
    over the trainer spec when there is one."""
    mcells = ""
    for c in cols:
        info = m.metrics.get(c)
        mcells += (f'<td class="num" title="lowest {_fmt(info["min"])} at step {info["min_step"]}, '
                   f'highest {_fmt(info["max"])} at step {info["max_step"]}">'
                   f'{_fmt(info["final"])}</td>') if info else "<td>—</td>"
    status = ("PASS" if m.verdict == "PASS" else "WARN" if m.verdict == "WARN" else "FAIL")
    steps = (f'{m.steps:,}' if m.steps is not None else "—")
    if m.target_steps:
        steps += f' <span class="note">/ {m.target_steps:,}</span>'
    named = (f'<b>{html.escape(m.version)}</b> <span class="note">{html.escape(m.label)}</span>'
             if m.version else f"<b>{html.escape(m.label)}</b>")
    return (
        f'<tr data-go="/models/{html.escape(m.receipt_id)}" class="click">'
        f'<td>{moon_svg(m.progress, False, "moon-xs")}</td>'
        f'<td>{named}<br>'
        f'<span class="note mono">{html.escape(m.receipt_id)}</span></td>'
        f'<td>{html.escape(m.when[:16].replace("T", " "))}</td>'
        f"<td>{steps}</td>"
        f'<td class="num">{_fmt(m.last_loss)}</td>'
        f"{mcells}"
        f'<td class="num">{("$%.2f" % m.cost_usd) if m.cost_usd is not None else "—"}</td>'
        f'<td class="num">{m.wall_s / 3600:.2f} h</td>'
        f'<td class="st {status}"><span class="dot"></span>{html.escape(m.verdict)}</td>'
        f'<td class="st {"PASS" if m.weights_exist else "NA"}">'
        f'{("%d ckpt" % len(m.checkpoint_steps)) if m.weights_exist else "gone"}</td>'
        f"</tr>"
    )


def _models_body(models: list[Any], cols: list[str], head: str, rows: list[str]) -> str:
    total_cost = sum(m.cost_usd or 0 for m in models)
    total_hours = sum(m.wall_s for m in models) / 3600
    kept = sum(1 for m in models if m.weights_exist)
    stats = (
        f'<div><label>Runs</label><div class="big" style="font-size:24px">{len(models)}</div></div>'
        f'<div><label>Weights still here</label><div class="big" style="font-size:24px">{kept}</div></div>'
        f'<div><label>GPU time</label><div class="big" style="font-size:24px">{total_hours:.1f} h</div></div>'
        f'<div><label>Spent</label><div class="big" style="font-size:24px">${total_cost:,.2f}</div></div>'
    )

    body = f"""<h1>Models</h1>
<p class="lede">Everything trained in this directory, read back off the receipts. There is no
separate database: a receipt already records the data, config, code and environment behind a
run, so this cannot drift from what happened.</p>
<dl class="stats">{stats}</dl>
<div class="panel" style="margin-top:14px">
<table class="models"><thead><tr>
  <th></th><th>what</th><th>when</th><th>steps</th><th>final loss</th>{head}
  <th>cost</th><th>time</th><th>verdict</th><th>weights</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<div class="panel note">
  <p><b>These numbers describe runs, not quality.</b> Loss is not comparable across objectives,
  and a metric a trainer reports about itself is a claim rather than a measurement. Ranking this
  table by final loss will tell you which run went smoothest, not which model is best.</p>
  <p><b>"weights: gone"</b> means the checkpoints were deleted after the run. The receipt still
  describes what happened; there is just nothing left to serve.</p>
</div>"""
    return body


def _pair(row: dict[str, Any], fmt: Callable[[Any], str] = str) -> str:
    """One before-and-after cell. Nothing here interprets the change."""
    a = row.get("from")
    b = row.get("to")
    if a == b:
        return f'<span class="same">{html.escape(fmt(a))}</span>'
    return (f'<span class="was">{html.escape(fmt(a))}</span>'
            f'<span class="arrow" aria-hidden="true">→</span>'
            f'<span class="now">{html.escape(fmt(b))}</span>')


def _num(v: Any) -> str:
    if v is None:
        return "not recorded"
    if isinstance(v, float):
        return _fmt(v)
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def page_diff(s: Session, left: str, right: str) -> str:
    """What changed between two runs, and nothing about why.

    Every row is a measurement taken from two receipts. The page states no
    cause, because a hypothesis set in the same type as a measurement is how a
    record stops being worth anything. See docs/RESPEC.md.
    """
    from .registry import diff, scan

    models = {m.receipt_id: m for m in scan(s.work_dir)}
    a, b = models.get(left), models.get(right)
    if a is None or b is None:
        missing = left if a is None else right
        return layout("models", "<h1>Not found</h1><div class='panel note'>No receipt "
                                f"<span class='mono'>{html.escape(missing)}</span> under "
                                f"{html.escape(str(s.work_dir))}.</div>", s)

    d = diff(a, b)
    snap = d["data"]

    data_rows = [f'<tr><td class="k">changed</td><td>{"yes" if snap["changed"] else "no"}</td></tr>']
    if "rows" in snap:
        delta = snap.get("rows_delta")
        sign = f' <span class="note">({delta:+,} rows)</span>' if isinstance(delta, int) else ""
        data_rows.append(f'<tr><td class="k">rows</td><td>{_pair(snap["rows"], _num)}{sign}</td></tr>')
    for key, label in (("id", "snapshot"), ("path", "file"), ("bytes", "size")):
        if key in snap:
            data_rows.append(f'<tr><td class="k">{label}</td><td>{_pair(snap[key], _num)}</td></tr>')

    cfg_rows = "".join(
        f'<tr><td class="k mono">{html.escape(k)}</td><td>{_pair(v, _num)}</td></tr>'
        for k, v in d["config"].items()) or (
        '<tr><td colspan="2" class="note">Nothing in the config moved.</td></tr>')
    if "effective_batch" in d:
        cfg_rows += ('<tr><td class="k">effective batch</td><td>'
                     f'{_pair(d["effective_batch"], _num)}'
                     '<span class="note"> batch x accumulation x devices</span></td></tr>')

    metric_rows = "".join(
        f'<tr><td class="k mono">{html.escape(k)}</td><td>{_pair(v, _num)}'
        + (f'<span class="note"> {v["delta"]:+.4g}</span>' if isinstance(v.get("delta"), (int, float)) else "")
        + "</td></tr>"
        for k, v in d["metrics"].items()) or (
        '<tr><td colspan="2" class="note">Neither run reported a metric to compare.</td></tr>')

    outcome = "".join(
        f'<tr><td class="k">{label}</td><td>{_pair(d[key], _num)}</td></tr>'
        for key, label in (("steps", "steps"), ("loss", "final loss"),
                           ("cost_usd", "cost"), ("verdict", "verdict"),
                           ("restarts", "restarts")))

    env_note = []
    if d["code"]["changed"]:
        env_note.append(f'<tr><td class="k">code</td><td>{_pair(d["code"], _num)}</td></tr>')
    if d["env"]["changed"]:
        env_note.append('<tr><td class="k">environment</td><td>the installed packages differ'
                        '</td></tr>')
    env_rows = "".join(env_note) or (
        '<tr><td colspan="2" class="note">Same code and the same environment.</td></tr>')

    def name(m: Any) -> str:
        return html.escape(m.version or m.label)

    body = f"""<h1>{name(a)} &rarr; {name(b)}</h1>
<p class="lede">What changed between two runs, read off their receipts. Every row is a
measurement. Nothing here says which change produced which result: that is a question the
record can inform and cannot answer.</p>
<div class="diff-heads">
  <div><label>from</label><b>{name(a)}</b>
    <p class="note mono">{html.escape(a.receipt_id)}</p>
    <p class="note">{html.escape(a.when[:16].replace("T", " "))}</p></div>
  <div><label>to</label><b>{name(b)}</b>
    <p class="note mono">{html.escape(b.receipt_id)}</p>
    <p class="note">{html.escape(b.when[:16].replace("T", " "))}</p></div>
</div>

<h2>Data</h2>
<div class="panel"><table class="kv diff"><tbody>{"".join(data_rows)}</tbody></table></div>

<h2>Settings</h2>
<div class="panel"><table class="kv diff"><tbody>{cfg_rows}</tbody></table></div>

<h2>Metrics the trainer reported</h2>
<div class="panel"><table class="kv diff"><tbody>{metric_rows}</tbody></table></div>

<h2>Outcome</h2>
<div class="panel"><table class="kv diff"><tbody>{outcome}</tbody></table></div>

<h2>Code and environment</h2>
<div class="panel"><table class="kv diff"><tbody>{env_rows}</tbody></table></div>

<div class="panel note"><p><b>A difference is not a cause.</b> Two runs usually differ in more
than one way, and the one you notice is not necessarily the one that mattered. To test a
suspicion, change that one thing and run it again: the next diff is the experiment.</p></div>
<p><a href="/models"><button class="ghost">Back to Models</button></a></p>"""
    return layout("models", body, s)


def lineage_block(s: Session, m: Any, models: list[Any]) -> str:
    """Where a run sits in its family, and what it can be compared against."""
    from .registry import ancestry, children, family_of

    chain = ancestry(models, m.receipt_id)
    kin = children(models, m.receipt_id)
    family = family_of(m)

    steps = []
    for other in chain:
        here = other.receipt_id == m.receipt_id
        label = html.escape(other.version or other.label)
        steps.append(
            f'<span class="lin-node{" here" if here else ""}">'
            + (label if here else f'<a href="/models/{html.escape(other.receipt_id)}">{label}</a>')
            + "</span>")
    for other in kin:
        steps.append(f'<span class="lin-node child">'
                     f'<a href="/models/{html.escape(other.receipt_id)}">'
                     f'{html.escape(other.version or other.label)}</a></span>')
    trail = ('<div class="lineage">' + '<span class="lin-link" aria-hidden="true">&rarr;</span>'.join(steps)
             + "</div>") if len(steps) > 1 else ""

    others = [o for o in models if o.receipt_id != m.receipt_id and family_of(o) == family]
    compare = "".join(
        f'<a class="ghost-link" href="/models/{html.escape(m.receipt_id)}/vs/'
        f'{html.escape(o.receipt_id)}">{html.escape(o.version or o.label)}'
        f' <span class="note">{html.escape(o.when[:10])}</span></a>'
        for o in others[:8])

    if not trail and not compare:
        return ('<div class="panel note">This is the only run of <b>'
                + html.escape(family) + '</b> in this workspace. Declare '
                '<span class="mono">lineage.parent</span> on the next one and they join up.</div>')
    return (f'<div class="panel"><label>Family</label><p><b>{html.escape(family)}</b>'
            + (f' &middot; <span class="note">{html.escape(m.version)}</span>' if m.version else "")
            + "</p>" + trail
            + (f'<label style="margin-top:16px">Compare with</label>'
               f'<div class="compare-list">{compare}</div>' if compare else "")
            + "</div>")


def page_model(s: Session, receipt_id: str) -> str:
    from .registry import scan

    all_models = scan(s.work_dir)
    match = next((m for m in all_models if m.receipt_id == receipt_id), None)
    if match is None:
        return layout("models", f"<h1>Not found</h1><div class='panel note'>No receipt "
                                f"<span class='mono'>{html.escape(receipt_id)}</span> under "
                                f"{html.escape(str(s.work_dir))}.</div>", s)

    m = match
    facts = {
        "trainer": m.trainer or "not stated",
        "model": m.model_name or "not stated",
        "revision": m.model_revision or "not pinned",
        "training data": m.data or "not stated",
        "steps": (f"{m.steps:,} of {m.target_steps:,}" if m.target_steps else f"{m.steps:,}")
                 if m.steps is not None else "unknown",
        "wall time": f"{m.wall_s / 3600:.2f} h",
        "cost": f"${m.cost_usd:,.2f}" if m.cost_usd is not None else "NOT ESTIMATED",
        "restarts": m.restarts,
        "stopped": m.stopped_reason or "ran to the end",
        "engine": f"moons-dont-talk {m.engine_version}",
        "receipt": m.receipt_id,
    }
    fact_rows = "".join(
        f'<tr><td class="k">{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>'
        for k, v in facts.items())

    met_rows = "".join(
        f'<tr><td class="mono">{html.escape(k)}</td><td class="num">{_fmt(i["final"])}</td>'
        f'<td class="num">{_fmt(i["min"])}<span class="note"> @{i["min_step"]}</span></td>'
        f'<td class="num">{_fmt(i["max"])}<span class="note"> @{i["max_step"]}</span></td>'
        f'<td class="num">{i["n"]}</td></tr>'
        for k, i in sorted(m.metrics.items()))
    met = (f'<h2>What the trainer reported</h2><div class="panel"><table><thead><tr>'
           f"<th>metric</th><th>final</th><th>lowest</th><th>highest</th><th>points</th>"
           f"</tr></thead><tbody>{met_rows}</tbody></table>"
           f'<p class="note">No "best" column, because whether high or low is better depends on '
           f"what the number means and mdt does not know.</p></div>") if met_rows else ""

    lineage = "<h2>Where it came from</h2>" + lineage_block(s, m, all_models)

    ck = ""
    if m.weights_exist:
        ck = (f'<h2>Weights</h2><div class="panel">'
              f'<p>{len(m.checkpoint_steps)} checkpoint(s), {m.checkpoint_bytes / 1e6:.1f} MB, '
              f'newest at step {max(m.checkpoint_steps):,}.</p>'
              f'<p class="mono note">{html.escape(str(m.checkpoint_dir))}</p></div>')
    else:
        ck = ('<h2>Weights</h2><div class="panel note">Nothing on disk. The checkpoints were '
              "deleted after the run, so this receipt describes a model you can no longer "
              "serve.</div>")

    fp = m.fingerprints or {}
    code = (fp.get("code") or {})
    fps = "".join(
        f'<tr><td class="k">{html.escape(k)}</td><td class="mono">{html.escape(str(v)[:88])}</td></tr>'
        for k, v in [
            ("config", fp.get("config_sha256", "")),
            ("code", code.get("git_head") or code.get("script_sha256") or "not recorded"),
            ("data", ", ".join(sorted((fp.get("data") or {}).keys())) or "not recorded"),
        ] if v)

    checks = "".join(
        f'<tr><td class="st {c.get("status")}"><span class="dot"></span>{c.get("status")}</td>'
        f'<td class="mono">{html.escape(str(c.get("check_id")))}</td>'
        f'<td>{html.escape(str(c.get("detail")))}</td></tr>'
        for c in m.checks)

    body = f"""<h1>{html.escape(m.label)}</h1>
<p class="lede">One run, as its receipt describes it.
<a href="/models">back to all models</a></p>
<div class="hero">{stars(4, 22)}{moon_svg(m.progress, False)}
  <div><div class="big">{(m.steps or 0):,}{f' / {m.target_steps:,}' if m.target_steps else ''}
  <span style="font-size:14px;color:var(--ink3)">steps</span></div>
  <p class="note"><b class="{m.verdict}">{html.escape(m.verdict)}</b> ·
  {m.failures} failed, {m.warnings} warned · {html.escape(str(facts["cost"]))}</p></div></div>
<h2>What it was</h2><div class="panel"><table class="kv"><tbody>{fact_rows}</tbody></table></div>
{lineage}
{met}
{ck}
<h2>What it is bound to</h2><div class="panel"><table class="kv"><tbody>{fps}</tbody></table>
<p class="note">Verify from Result while a run is loaded, or
<span class="mono">mdt verify {html.escape(str(m.path))}</span>.</p></div>
<h2>Every check</h2><div class="panel"><table><tbody>{checks}</tbody></table></div>"""
    return layout("models", body, s)


# ---------------------------------------------------------------- config writing
#: What Setup writes when a key has no value yet. These apply to a new config
#: only: a key already in the file is never replaced by its default here.
CONFIG_DEFAULTS: dict[str, dict[str, Any]] = {
    "run": {"max_restarts": 3, "resume": True},
    "requirements": {"min_free_disk_gb": 5},
    "environment": {"target": TARGET_LOCAL},
}


def build_config(body: dict[str, Any], work_dir: Path,
                 existing: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Fold the form's fields into the config that is already there.

    Setup shows a subset of what a job config can hold. It used to rebuild the
    whole file from that subset, so opening the page and pressing Save with
    nothing edited dropped max_seq_len, stall settings, eval data and the rest,
    and reset num_devices to 1, which is a multiplier on both the projected cost
    and the effective batch. Anything the form does not own is carried through
    untouched.
    """

    def num(x, default=None):
        try:
            return float(x) if x not in (None, "") else default
        except (TypeError, ValueError):
            return default

    def whole(x, default):
        v = num(x)
        return int(v) if v is not None else default

    try:
        params = json.loads(body.get("params") or "{}")
        if not isinstance(params, dict):
            params = {}
    except json.JSONDecodeError:
        params = {}

    cfg: dict[str, Any] = copy.deepcopy(existing or {})
    cfg["version"] = 1
    for section, defaults in CONFIG_DEFAULTS.items():
        block = cfg.setdefault(section, {})
        for key, value in defaults.items():
            block.setdefault(key, value)
    for section in ("train", "economics", "environment"):
        cfg.setdefault(section, {})

    cfg["train"].update({
        "trainer": body.get("trainer") or "my_trainer:MyTrainer",
        "max_steps": whole(body.get("max_steps"), 400),
        "per_device_batch_size": whole(body.get("batch"), 8),
        "grad_accum": whole(body.get("grad_accum"), 1),
        "num_devices": max(1, whole(body.get("devices"), 1)),
        "checkpoint_every": whole(body.get("checkpoint_every"), 50),
        "learning_rate": num(body.get("learning_rate"), 2e-4),
        "output_dir": body.get("output_dir") or "runs/exp1",
    })
    cfg["run"]["seed"] = whole(body.get("seed"), 0)

    target = str(body.get("target") or TARGET_LOCAL)
    cfg["environment"]["target"] = target if target in TARGETS else TARGET_LOCAL
    cfg["environment"]["device"] = body.get("device_name") or ""

    cfg["params"] = params
    if body.get("dataset"):
        cfg.setdefault("data", {})["train"] = body["dataset"]
    if body.get("model"):
        cfg.setdefault("model", {}).update(
            {"name": body["model"], "revision": body.get("revision") or ""})
    for key, section in (("max_hours", "requirements"), ("max_cost_usd", "requirements"),
                         ("gpu_hourly_usd", "economics")):
        v = num(body.get(key))
        if v is not None:
            cfg[section][key] = v
        else:
            cfg[section].pop(key, None)   # cleared in the form means cleared in the file
    return cfg


def read_config_file(path: Path) -> dict[str, Any]:
    """The config as written, or {} if there is not one that parses."""
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
    except (OSError, ValueError, ImportError):
        return {}
    return data if isinstance(data, dict) else {}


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
    #: Bytes per write. A single write larger than the socket send buffer
    #: intermittently loses its tail on Windows loopback: the client receives
    #: exactly one buffer (65,459 bytes of a 108 KB page) and then waits for a
    #: remainder that never arrives. The same bytes written in 16 KB pieces
    #: arrived whole 600 times out of 600. Pages crossed 64 KB in v0.10.0, which
    #: is when a latent bug became a page that loads half way.
    WRITE_CHUNK = 16384

    def _write_body(self, body: bytes) -> None:
        view = memoryview(body)
        for start in range(0, len(view), self.WRITE_CHUNK):
            self.wfile.write(view[start:start + self.WRITE_CHUNK])

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self._write_body(body)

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
        except Exception:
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
            self.send_header("location", "/plan")
            self.send_header("content-length", "0")
            self.end_headers()
            return
        old = path.lstrip("/")
        if old in RENAMED:
            # These were the wizard's names. Somebody's bookmark still works.
            self.send_response(302)
            self.send_header("location", "/" + RENAMED[old])
            self.send_header("content-length", "0")
            self.end_headers()
            return
        pages = {"/plan": page_plan, "/preflight": page_preflight,
                 "/run": page_run, "/result": page_result, "/models": page_models,
                 "/guide": page_guide}
        if path in pages:
            return self.html(pages[path](s))
        if path.startswith("/models/"):
            rest = path[len("/models/"):]
            if "/vs/" in rest:
                left, _, right = rest.partition("/vs/")
                return self.html(page_diff(s, left, right))
            return self.html(page_model(s, rest))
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
            self._write_body(body)
            return
        if path == "/api/train/status":
            return self.json_out(self.train_status(s))
        if path == "/api/gate/status":
            return self.json_out(self.gate_status(s))
        if path == "/dashboard":
            r = s.run_result
            if r is not None and r.dashboard_path and Path(r.dashboard_path).exists():
                return self.html(Path(r.dashboard_path).read_text(encoding="utf-8"))
            return self.html(layout("result", "<h1>No dashboard yet</h1>", s), 404)
        self.html(layout("plan", "<h1>Not found</h1>", s), 404)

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
                return self.json_out({**info, "card": self.data_card(s)})

            if path == "/api/files/copy":
                body = self.read_json()
                return self.json_out(self.copy_in(s, str(body.get("name", "")),
                                                  str(body.get("text", ""))))

            if path == "/api/hf/splits":
                name = str(self.read_json().get("dataset", "")).strip()
                if not name:
                    return self.json_out({"ok": False, "error": "give a dataset id"}, 400)
                return self.json_out(hf_splits(name))

            if path == "/api/hf/fetch":
                body = self.read_json()
                name = str(body.get("dataset", "")).strip()
                config = str(body.get("config", "") or "default")
                split = str(body.get("split", "") or "train")
                if not name:
                    return self.json_out({"ok": False, "error": "give a dataset id"}, 400)
                # a downloaded dataset lands in the working directory as a plain
                # file, because that is all it is once it is here
                safe = "".join(ch if ch.isalnum() or ch in "-._" else "-"
                               for ch in f"{name}-{config}-{split}")
                dest = s.work_dir / "data" / f"{safe}.jsonl"
                res = hf_fetch(name, config, split, int(body.get("n") or 500), dest)
                if res.get("ok"):
                    try:
                        # forward slashes: the page puts this straight into the
                        # path box, and a backslash there is a JS escape
                        res["rel"] = str(Path(res["path"]).relative_to(s.work_dir)).replace(chr(92), "/")
                    except ValueError:
                        res["rel"] = res["path"]
                return self.json_out(res)

            if path == "/api/dataset/stomp":
                p = self._resolve(s, str(self.read_json().get("path", "")))
                if p is None:
                    return self.json_out({"ok": False, "error": "no such file"}, 400)
                result = stomp(p)
                if result.get("ok") and s.dataset.get("path"):
                    s.dataset["stomp"] = result
                    self.fold_battery(s, result)
                return self.json_out({**result, "card": self.data_card(s)})

            if path == "/api/dataset/edit":
                body = self.read_json()
                src = self._resolve(s, str(body.get("source", "")))
                if src is None:
                    return self.json_out({"ok": False, "error": "no such source file"}, 400)
                raw_dest = str(body.get("dest", "")).strip()
                if not raw_dest:
                    return self.json_out({"ok": False, "error": "give the new file a name"}, 400)
                dest = Path(raw_dest)
                if not dest.is_absolute():
                    dest = src.parent / dest
                res = apply_edits(src, body.get("edits") or {}, dest)
                if res.get("ok"):
                    try:
                        # forward slashes: the page puts this straight into the
                        # path box, and a backslash there is a JS escape
                        res["rel"] = str(Path(res["path"]).relative_to(s.work_dir)).replace(chr(92), "/")
                    except ValueError:
                        res["rel"] = res["path"]
                return self.json_out(res)

            if path == "/api/config":
                body = self.read_json()
                # The file, not the session's copy: an agent or an editor may
                # have written it since this server started, and Save must fold
                # into what is actually on disk.
                cfg = build_config(body, s.work_dir, read_config_file(s.config_path))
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
                return self.json_out(self.start_gate(s, bool(self.read_json().get("full"))))

            if path == "/api/verify":
                r = s.run_result
                if r is None or not r.receipt_path:
                    return self.json_out({"ok": False, "error": "no receipt to verify yet"}, 400)
                from .receipt import INVALID, STALE, TAMPERED, VALID, verify_receipt

                res = verify_receipt(r.receipt_path)
                tail = {
                    VALID: "nothing bound to this receipt has changed.",
                    STALE: "only the Python environment moved; re-run the gate to be sure.",
                    INVALID: "the data, config or code changed, so the verdict no longer applies.",
                    TAMPERED: "the receipt body no longer matches its own hash. Do not trust it.",
                }[res.status]
                return self.json_out({"ok": True, "status": res.status, "tail": tail,
                                      "reasons": res.reasons})

            if path == "/api/train/stop":
                s.stop_flag = True
                return self.json_out({"ok": True})

            if path == "/api/train":
                return self.json_out(self.start_run(s))
        except Exception as exc:  # a stack trace belongs in the response, not the void
            traceback.print_exc()
            return self.json_out({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
        self.json_out({"ok": False, "error": "no such route"}, 404)

    # ---- actions
    def data_card(self, s: "Session") -> str:
        """The Data square, rendered here rather than rebuilt in JavaScript.

        The square is the confirmation that a drop worked, so it has to come
        from whatever just counted the rows. Building it a second time in the
        browser is two implementations of one summary, and they drift."""
        from . import pages_dataset as pd

        ok, note = dinostomp_available()
        return pd.data_card(s.dataset, ok, note)

    def fold_battery(self, s: "Session", result: dict[str, Any]) -> None:
        """Put the battery's verdict where the checks live.

        Before this, running it filled a panel and the square still said the
        battery was UNAVAILABLE, which is the state the check reports when it
        has not run. A check that HAS run must not read as one that did not.
        """
        counts = result.get("counts") or {}
        fails, warns = int(counts.get("fail", 0)), int(counts.get("warn", 0))
        status = "FAIL" if fails else ("WARN" if warns else "PASS")
        total = int(result.get("total") or 0)
        detail = (f"{total} checks: {fails} fail, {warns} warn, "
                  f"{int(counts.get('pass', 0))} pass, {int(counts.get('n/a', 0))} n/a")
        checks = [c for c in (s.dataset.get("checks") or []) if c.get("check") != "dinostomp"]
        checks.append({"check": "dinostomp", "status": status, "detail": detail})
        s.dataset["checks"] = checks
    def copy_in(self, s: Session, name: str, text: str) -> dict[str, Any]:
        """Take a dropped or chosen file into the working directory.

        The word is "copy", not "upload". It goes from one place on this machine
        to another place on this machine, and the destination is stated."""
        safe = Path(name).name
        if not safe or safe.startswith("."):
            return {"ok": False, "error": "that file has no usable name"}
        if Path(safe).suffix.lower() not in (".jsonl", ".ndjson", ".json", ".csv", ".tsv"):
            return {"ok": False, "error": f"cannot read {Path(safe).suffix or 'that file type'}; "
                                          "JSONL, NDJSON, CSV and TSV only"}
        dest_dir = s.work_dir / "data"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / safe
        n = 1
        while dest.exists():                 # never overwrite something already here
            dest = dest_dir / f"{Path(safe).stem}.{n}{Path(safe).suffix}"
            n += 1
        try:
            dest.write_text(text, encoding="utf-8")
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "path": str(dest), "bytes": dest.stat().st_size,
                "rel": str(dest.relative_to(s.work_dir)).replace("\\", "/")}

    def _resolve(self, s: Session, raw: str) -> Optional[Path]:
        """A path from the page, made absolute against the working directory."""
        raw = raw.strip()
        if not raw:
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = s.work_dir / p
        return p if p.exists() and p.is_file() else None

    def start_gate(self, s: Session, full: bool) -> dict[str, Any]:
        """The full gate launches the trainer, so it runs on a thread and the
        page polls. The quick pass is fast but takes the same road, because two
        code paths for one answer is how they come to disagree."""
        from .config import ConfigError, load_config

        if s.gate_thread is not None and s.gate_thread.is_alive():
            return {"ok": False, "error": "a gate is already running"}
        if not s.config_path.exists():
            return {"ok": False, "error": f"no config at {s.config_path}; stage 2 writes it"}
        try:
            load_config(s.config_path)
        except ConfigError as exc:
            return {"ok": False, "error": str(exc)}

        s.gate = None
        s.gate_lines = [f"reading {s.config_path.name}"]

        def work() -> None:
            from .findings import coverage, verdict
            from .gate import run_gate, run_plan
            from .report import VERDICT_LINE

            try:
                cfg = load_config(s.config_path)
                if full:
                    s.gate_lines.append("launching the trainer for a few real steps")
                    res = run_gate(cfg, with_canary=True, write=True)
                    findings = res.findings
                    receipt = (res.receipt or {}).get("receipt_id")
                else:
                    findings = run_plan(cfg)
                    receipt = None
                cov = coverage(findings)
                v = verdict(findings)
                by_phase = []
                for phase, title in PHASE_TITLES.items():
                    group = [f.to_dict() for f in findings if f.phase == phase]
                    if group:
                        by_phase.append({"title": title, "checks": group})
                s.gate = {
                    "ok": True, "full": full, "verdict": v, "line": VERDICT_LINE[v],
                    "receipt": receipt,
                    "coverage": (f"{cov['total']} checks, {cov['applicable']} applicable: "
                                 f"{cov['pass']} pass, {cov['warn']} warn, {cov['fail']} fail; "
                                 f"{cov['not_applicable']} n/a, {cov['unavailable']} unavailable"),
                    "phases": by_phase,
                    "checks": [f.to_dict() for f in findings],
                }
            except Exception as exc:
                traceback.print_exc()
                s.gate = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        s.gate_thread = threading.Thread(target=work, daemon=True)
        s.gate_thread.start()
        return {"ok": True, "started": True}

    def gate_status(self, s: Session) -> dict[str, Any]:
        alive = s.gate_thread is not None and s.gate_thread.is_alive()
        if alive or s.gate is None:
            return {"done": False, "lines": s.gate_lines[-6:]}
        return {"done": True, "lines": s.gate_lines[-6:], **s.gate}

    def start_run(self, s: Session) -> dict[str, Any]:
        from .config import load_config
        from .run import run_training

        if s.run_thread is not None and s.run_thread.is_alive():
            return {"ok": False, "error": "a run is already going"}
        if not s.config_path.exists():
            return {"ok": False, "error": f"no config at {s.config_path}"}

        s.run_lines, s.run_result, s.run_error = [], None, None
        s.run_events = []
        s.stop_flag = False

        def work() -> None:
            try:
                cfg = load_config(s.config_path)
                s.run_result = run_training(cfg, with_gate=True, on_line=s.run_lines.append,
                                            should_stop=lambda: s.stop_flag,
                                            on_event=s.run_events.append)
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
        return {
            "lines": s.run_lines[-40:],
            "running": alive,
            "done": not alive and (r is not None or s.run_error is not None),
            "error": s.run_error,
            "hero": hero,
            "charts": self.live_charts(r),
            "checkpoints": self.live_checkpoints(s),
            "events": event_timeline(
                [e.to_dict() for e in s.run_events],
                "Nothing yet. Every decision the supervisor makes lands here as it happens.",
            ),
        }

    def live_charts(self, r: Any) -> str:
        """The loss curve as it happens, drawn server-side.

        The same `_chart` the dashboard uses, so the picture during the run and
        the picture in the receipt are the same picture."""
        if r is None:
            return ""
        from .dashboard import _chart

        curve = r.curve()
        if len(curve) < 2:
            return ""
        events = [(a.resumed_from_step, "restart") for a in r.attempts
                  if getattr(a, "resumed_from_step", None)]
        events += [(st, "checkpoint") for st in sorted(set(r.checkpoints or []))]
        out = [f'<h2>Loss</h2><div class="panel">{_chart(curve, events)}</div>']
        for key, title in (("grad_norm", "Gradient norm"), ("lr", "Learning rate")):
            series = sorted(dict((r.metrics or {}).get(key, [])).items())
            if len(series) >= 2:
                out.append(f'<h3 class="chart-h">{html.escape(title)}</h3>'
                           f'<div class="panel">{_chart(series, events)}</div>')
        return "".join(out)

    def live_checkpoints(self, s: Session) -> str:
        from .config import ConfigError, load_config

        try:
            cfg = load_config(s.config_path)
        except (ConfigError, OSError):
            return ""
        cks = checkpoints_on_disk(cfg)
        if not cks:
            return ""
        rows = "".join(
            f'<tr><td class="mono">{c["name"]}</td>'
            f'<td>{c["bytes"] / 1e6:.1f} MB</td>'
            f'<td class="mono">{html.escape(c["files"])}</td>'
            f'<td class="st {"PASS" if c["complete"] else "WARN"}">'
            f'<span class="dot"></span>{"complete" if c["complete"] else "unfinished"}</td></tr>'
            for c in cks[-8:]
        )
        return (f'<h2>Checkpoints on disk ({len(cks)})</h2><div class="panel">'
                f'<table><thead><tr><th>step</th><th>size</th><th>files</th><th></th></tr></thead>'
                f"<tbody>{rows}</tbody></table>"
                f'<p class="note">"unfinished" means the state file is missing, so the save did '
                f"not complete. A resume skips those.</p></div>")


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
