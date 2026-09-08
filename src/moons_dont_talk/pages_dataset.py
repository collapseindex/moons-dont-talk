"""Stage 1's markup and script, kept out of an f-string.

The page used to be built inside an f-string, and a `\\'` in an inline `onclick`
collapsed to `'` because the surrounding Python string was not raw. That is one
character, and it made every button on the page do nothing, because a single
syntax error stops the whole script.

Two rules came out of that and both are load-bearing:

- **No inline event handlers.** Every control carries a `data-act` attribute and
  one delegated listener dispatches on it. Nothing quotes JavaScript inside an
  HTML attribute inside a Python string any more.
- **The script is a plain constant**, formatted with `%` only where a value is
  genuinely needed, so braces and backslashes mean what they say.

`tests/test_pages.py` parses this with node when node is present, which is the
check that would have caught it.
"""

from __future__ import annotations


import html
from pathlib import Path

from .pixel_art import pixel_scene

SCRIPT = r"""
let LAST = null;
let EDITS = {delete: new Set(), set: {}};

const $ = (id) => document.getElementById(id);
const esc = (x) => String(x).replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const val = (id) => { const e = $(id); return e ? e.value.trim() : ''; };

async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'content-type': 'application/json'},
                              body: JSON.stringify(body)});
  return await r.json();
}

// one listener for the whole page; controls say what they are with data-act
document.addEventListener('click', (ev) => {
  const el = ev.target.closest('[data-act]');
  if (!el) return;
  const act = el.dataset.act;
  if (act === 'hf') { ev.preventDefault(); showHf(); }
  else if (act === 'splits') { ev.preventDefault(); splits(); }
  else if (act === 'grab') { ev.preventDefault(); grab(); }
  else if (act === 'battery') { ev.preventDefault(); battery(); }
  else if (act === 'save') { ev.preventDefault(); save(); }
  else if (act === 'reset') { ev.preventDefault(); renderRows(); }
  else if (act === 'choose') { ev.preventDefault(); $('filepick').click(); }
  else if (act === 'quality') { ev.preventDefault(); openSheet('quality'); }
  else if (act === 'rows') { ev.preventDefault(); openSheet('rows'); }
  else if (act === 'swap') { ev.preventDefault(); swap(); }
});
document.addEventListener('click', (ev) => {
  const el = ev.target.closest('[data-sheet]');
  if (el) { ev.preventDefault(); openSheet(el.dataset.sheet); }
});
document.addEventListener('change', (ev) => {
  const el = ev.target;
  if (el.dataset.act === 'drop') {
    const i = +el.dataset.row;
    if (el.checked) EDITS.delete.add(i); else EDITS.delete.delete(i);
    const tr = $('r' + i); if (tr) tr.style.opacity = el.checked ? '.35' : '1';
    touched();
  } else if (el.id === 'filepick') {
    upload(el.files);
  }
});
document.addEventListener('input', (ev) => {
  const el = ev.target;
  if (el.dataset.act !== 'cell') return;
  const i = +el.dataset.row;
  EDITS.set[i] = EDITS.set[i] || {};
  EDITS.set[i][el.dataset.col] = el.value;
  touched();
});

function showHf() {
  const pane = $('hfpane');
  pane.style.display = (pane.style.display === 'none') ? 'block' : 'none';
  if (pane.style.display === 'block') $('hfid').focus();
}

async function upload(files) {
  if (!files || !files.length) return;
  const f = files[0];
  busy('copying ' + f.name + ' into the workspace…');
  const text = await f.text();
  const j = await post('/api/files/copy', {name: f.name, text: text});
  if (!j.ok) { busy(''); setCard(EMPTY_CARD); busy(j.error); return; }
  inspect(j.rel);
}

// ---- hugging face
async function splits() {
  const id = val('hfid');
  if (!id) return;
  const el = $('hfsplits');
  el.innerHTML = '<p class="note">asking Hugging Face…</p>';
  const j = await post('/api/hf/splits', {dataset: id});
  if (!j.ok) { el.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
  let opts = '';
  for (const sp of j.splits)
    opts += '<option value="' + esc(sp.config) + '|' + esc(sp.split) + '">'
         + esc(sp.config) + ' · ' + esc(sp.split) + '</option>';
  el.innerHTML = '<div class="row" style="grid-template-columns:2fr 1fr auto;margin-top:10px">'
    + '<div><label for="hfsplit">Split</label><select id="hfsplit">' + opts + '</select></div>'
    + '<div><label for="hfn">Rows</label><input id="hfn" type="number" value="500"></div>'
    + '<div style="align-self:end"><button data-act="grab">Download</button></div></div>';
}

async function grab() {
  const sel = $('hfsplit').value.split('|');
  busy('downloading…');
  const j = await post('/api/hf/fetch',
    {dataset: val('hfid'), config: sel[0], split: sel[1], n: +val('hfn')});
  if (!j.ok) { $('hfsplits').innerHTML = '<div class="err">' + esc(j.error) + '</div>';
               busy(''); return; }
  $('hfpane').style.display = 'none';
  inspect(j.rel);
}

// ---- reading it
// The square is the confirmation. It is rendered by the server that did the
// counting, so the number on it is the number that was measured rather than a
// second implementation of the same summary in JavaScript.
function setCard(html) {
  const card = $('data-card');
  if (card && html) card.outerHTML = html;
}

function busy(message) {
  const card = $('data-card');
  if (card) {
    const note = card.querySelector('.data-busy');
    if (note) note.textContent = message;
  }
}

async function inspect(path) {
  if (!path) return;
  busy('reading…');
  const j = await post('/api/dataset', {path: path});
  if (!j.ok) {
    const card = $('data-card');
    if (card) {
      const note = card.querySelector('.data-busy');
      if (note) note.innerHTML = '<span class="FAIL">' + esc(j.error) + '</span>';
    }
    return;
  }
  LAST = j;
  EDITS = {delete: new Set(), set: {}};
  setCard(j.card);
  renderQuality();
  renderRows();
}

function swap() {
  LAST = null;
  setCard(EMPTY_CARD);
}

function openSheet(which) {
  const sheet = $('datasheet');
  if (!sheet || !LAST) return;
  for (const panel of sheet.querySelectorAll('.sheet-panel'))
    panel.hidden = (panel.id !== 'sheet-' + which);
  for (const tab of sheet.querySelectorAll('[data-sheet]'))
    tab.classList.toggle('on', tab.dataset.sheet === which);
  if (typeof sheet.showModal === 'function') { if (!sheet.open) sheet.showModal(); }
  else sheet.setAttribute('open', 'open');
}

function stat(k, v) {
  return '<div><label>' + k + '</label><div class="big" style="font-size:24px">' + v + '</div></div>';
}

// What the checks found, and the deeper battery if it is installed.
function renderQuality() {
  const j = LAST;
  if (!j) return;
  let h = '<h3>Quality</h3><p class="note mono">' + esc(j.path) + '</p>'
    + '<h4>Quick checks</h4><table><tbody>';
  for (const c of j.checks)
    h += '<tr><td class="st ' + c.status + '"><span class="dot"></span>' + c.status
      + '</td><td class="mono">' + esc(c.check) + '</td><td>' + esc(c.detail) + '</td></tr>';
  h += '</tbody></table><h4>The full battery</h4><p>' + BATTERY + '</p>'
    + '<div id="battery"></div>';
  $('sheet-quality').innerHTML = h;
}

function renderRows() {
  const j = LAST;
  if (!j) return;
  EDITS = {delete: new Set(), set: {}};
  let h = '<h3>Rows</h3><div class="panel"><div class="row">'
    + stat('Rows', j.rows_seen.toLocaleString() + (j.exact_count ? '' : '+'))
    + stat('Columns', j.columns.length)
    + stat('Size', (j.bytes / 1048576).toFixed(2) + ' MB') + '</div>'
    + '<p class="note mono">' + esc(j.path) + '</p></div>';

  if (j.distributions && j.distributions.length) {
    h += '<h4>Classes</h4>';
    for (const d of j.distributions) {
      h += '<div class="panel"><div class="dist-h"><b>' + esc(d.column) + '</b>'
        + '<span class="note">' + d.distinct + ' distinct'
        + (d.counted < j.rows_seen ? ' · counted over ' + d.counted.toLocaleString() + ' rows' : '')
        + '</span></div>';
      for (const v of d.values) {
        h += '<div class="dist"><span class="k" title="' + esc(v.value) + '">'
          + esc(v.value === '' ? '(empty)' : v.value) + '</span>'
          + '<span class="track"><i style="width:' + (v.rel * 100).toFixed(2) + '%"></i></span>'
          + '<span class="v">' + v.pct.toFixed(1) + '%</span>'
          + '<span class="n">' + v.count.toLocaleString() + '</span></div>';
      }
      h += '</div>';
    }
  }

  h += '<h4>First ' + j.preview.length + ' rows</h4>'
    + '<p class="lede">Change a value or tick a row to drop it. Saving writes a <b>new</b> file and '
    + 'leaves this one alone, because a receipt fingerprints the data behind a run.</p>'
    + '<div class="panel"><table class="edit"><thead><tr><th class="drop">drop</th><th>#</th>';
  for (const c of j.columns) h += '<th>' + esc(c) + '</th>';
  h += '</tr></thead><tbody>';
  for (let i = 0; i < j.preview.length; i++) {
    const row = j.preview[i];
    h += '<tr id="r' + i + '"><td class="drop">'
      + '<input type="checkbox" data-act="drop" data-row="' + i + '"></td>'
      + '<td class="note">' + i + '</td>';
    for (const c of j.columns) {
      let v = row[c];
      if (v === undefined) v = '';
      if (typeof v === 'object' && v !== null)
        h += '<td class="mono note" title="nested value, not editable here">'
          + esc(JSON.stringify(v).slice(0, 80)) + '</td>';
      else
        h += '<td><input class="cell" data-act="cell" data-row="' + i + '" data-col="' + esc(c)
          + '" value="' + esc(String(v)) + '"></td>';
    }
    h += '</tr>';
  }
  h += '</tbody></table></div>';

  h += '<div class="panel" id="savebar" style="display:none">'
    + '<div class="row" style="grid-template-columns:1fr auto auto;align-items:end">'
    + '<div><label for="dest">Save the edited copy as</label>'
    + '<input id="dest" value="' + esc(suggest(j.path)) + '"></div>'
    + '<button data-act="save">Save a new file</button>'
    + '<button class="ghost" data-act="reset">Discard edits</button></div>'
    + '<p class="note" id="editnote"></p></div>';
  $('sheet-rows').innerHTML = h;
}

function suggest(p) {
  const name = p.split(/[\\/]/).pop();
  const dot = name.lastIndexOf('.');
  return (dot > 0 ? name.slice(0, dot) : name) + '.edited' + (dot > 0 ? name.slice(dot) : '');
}

function touched() {
  const n = EDITS.delete.size, m = Object.keys(EDITS.set).length;
  $('savebar').style.display = (n || m) ? 'block' : 'none';
  $('editnote').textContent = n + ' row(s) dropped, ' + m + ' row(s) changed. '
    + 'The original file is not modified.';
}

async function save() {
  const j = await post('/api/dataset/edit', {
    source: LAST.path, dest: val('dest'),
    edits: {delete: [...EDITS.delete], set: EDITS.set}
  });
  const note = $('editnote');
  if (!j.ok) { note.innerHTML = '<span class="FAIL">' + esc(j.error) + '</span>'; return; }
  note.innerHTML = 'wrote <span class="mono">' + esc(j.path) + '</span>: ' + j.kept
    + ' kept, ' + j.removed + ' dropped, ' + j.changed + ' changed. Loading it…';
  setTimeout(() => inspect(j.rel), 300);
}

async function battery() {
  const el = $('battery');
  el.innerHTML = '<p class="note">running the battery…</p>';
  const j = await post('/api/dataset/stomp', {path: LAST.path});
  if (!j.ok) { el.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
  const c = j.counts || {};
  const cls = {fail: 'FAIL', warn: 'WARN', pass: 'PASS'};
  let h = '<h3 class="chart-h">' + j.total + ' checks · ' + (c.fail || 0) + ' fail, '
    + (c.warn || 0) + ' warn, ' + (c.pass || 0) + ' pass, ' + (c['n/a'] || 0) + ' n/a</h3>'
    + '<table><tbody>';
  let shown = 0;
  for (const f of j.findings) {
    if (f.level === 'n/a' || f.level === 'unavailable') continue;
    shown++;
    h += '<tr><td class="st ' + (cls[f.level] || 'NA') + '"><span class="dot"></span>' + f.level
      + '</td><td class="mono">' + esc(f.slug) + '</td><td>' + esc(f.detail) + '</td></tr>';
  }
  h += '</tbody></table><p class="note">' + shown + ' checks had something to say; '
    + (c['n/a'] || 0) + ' did not apply to this file.</p>';
  el.innerHTML = h;
  // The square's own checks line says what has been run, so a battery that has
  // been run has to show up there and not only in here.
  setCard(j.card);
}

// ---- drag and drop, over the whole page
const zone = document.body;
['dragenter', 'dragover'].forEach(e => zone.addEventListener(e, (ev) => {
  ev.preventDefault(); document.body.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(e => zone.addEventListener(e, (ev) => {
  ev.preventDefault();
  if (e === 'dragleave' && ev.relatedTarget) return;
  document.body.classList.remove('dragging');
}));
zone.addEventListener('drop', (ev) => {
  if (ev.dataTransfer && ev.dataTransfer.files.length) upload(ev.dataTransfer.files);
});
"""


def script(battery_html: str, autoload: str, empty_card: str = "") -> str:
    """The page script, with the two values the server decides.

    Wrapped, because separate `<script>` blocks on one page share one script
    scope. This one and the plan's save script both wanted the name `esc`, and
    the browser answered by refusing to parse the second of them and skipping
    it whole: the drop box, drag and drop, the picker, the Hugging Face pane,
    the row editor and the battery all stopped existing, on a page that still
    returned 200. Nothing out here needs a name from in there, so nothing
    leaves. `tests/test_pages.py` runs every script of every page in one
    context now, which is the check that would have caught it.
    """
    return (
        "(() => {\n"
        + "const BATTERY = " + _js_string(battery_html) + ";\n"
        + "const EMPTY_CARD = " + _js_string(empty_card) + ";\n"
        + SCRIPT
        + (f"\ninspect({_js_string(autoload)});\n" if autoload else "")
        + "\n})();\n"
    )


def _js_string(text: str) -> str:
    """A Python string as a JavaScript string literal, quoting done once, here."""
    import json as _json

    return _json.dumps(text)


def data_card(dataset: dict, dino_ok: bool, dino_note: str) -> str:
    """The Data square: what is bound to this run, or the way to bind something.

    Two states, because the workflow has two shapes. An agent brings the data,
    writes the config and hands the job over, and then the useful thing is a
    summary of what it chose. Nobody has been here yet, and then the useful
    thing is a way in. Showing the intake to somebody whose data is already
    chosen is asking a question that has been answered.
    """
    if not dataset.get("ok"):
        return ('<section class="setup-section setup-data setup-data-empty" id="data-card">'
                + _card_head("data", "Data", "What trains it.")
                + INTAKE + '<p class="note data-busy" role="status" aria-live="polite"></p>'
                + "</section>")

    # The workspace-relative name, because the absolute path is mostly the part
    # a person already knows and it pushes the number they came for off the row.
    full = str(dataset.get("path", ""))
    path = html.escape(dataset.get("rel") or Path(full).name or full)
    rows = dataset.get("rows_seen")
    exact = dataset.get("exact_count")
    columns = [str(c) for c in (dataset.get("columns") or [])]
    checks = dataset.get("checks") or []
    worst = _worst(checks)
    counts = {}
    for c in checks:
        counts[c.get("status", "NA")] = counts.get(c.get("status", "NA"), 0) + 1
    tally = ", ".join(f"{n} {status.lower()}" for status, n in sorted(counts.items())
                      if status in ("PASS", "WARN", "FAIL"))
    # A battery that has run says so here. Reading "UNAVAILABLE" on a check that
    # was performed is the same lie as reading PASS on one that was not.
    dino = next((c for c in checks if c.get("check") == "dinostomp"), None)
    if dino and dino.get("status") != "UNAVAILABLE":
        tally += f" &middot; battery {html.escape(str(dino.get('detail', '')))}"

    # `distributions` puts the columns that look like labels first, so the first
    # one is the balance worth showing in a square.
    dists = dataset.get("distributions") or []
    balance = ""
    if dists:
        d = dists[0]
        values = d.get("values") or []
        shown = " &middot; ".join(
            f'{html.escape(str(v.get("value")))} {v.get("pct", 0):.0f}%' for v in values[:3])
        more = int(d.get("distinct") or len(values))
        balance = (f'<dd><span class="mono">{html.escape(str(d.get("column")))}</span> '
                   + shown + (f" &middot; {more} classes" if more > 3 else "") + "</dd>")

    return ('<section class="setup-section setup-data" id="data-card">'
            + _card_head("data", "Data", "What trains it.")
            + '<dl class="data-facts">'
            + f'<dt>file</dt><dd class="mono" title="{html.escape(full)}">{path}</dd>'
            + (f'<dt>rows</dt><dd>{rows:,}{"" if exact else " seen"}</dd>' if rows else "")
            + (f'<dt>columns</dt><dd>{html.escape(", ".join(columns))}</dd>' if columns else "")
            + (f"<dt>balance</dt>{balance}" if balance else "")
            + (f'<dt>checks</dt><dd class="{worst}"><span class="dot"></span>{tally}</dd>'
               if tally else "")
            + "</dl>"
            + '<p class="note data-busy" role="status" aria-live="polite"></p>'
            + '<div class="data-actions">'
            + '<button data-act="quality">Quality check</button>'
            + '<button class="ghost" data-act="rows">See the rows</button>'
            + '<button class="ghost" data-act="swap">Use different data</button></div>'
            + "</section>")


def _worst(checks: list) -> str:
    """The loudest status among the checks, for the colour of one line."""
    for status in ("FAIL", "WARN", "PASS"):
        if any(c.get("status") == status for c in checks):
            return status
    return "NA"


def _card_head(icon: str, title: str, note: str) -> str:
    from .pages_setup import _heading

    return _heading(icon, title, note)


#: The way in, for a workspace nothing has been brought to yet. One box: a path
#: field and a directory browser sat beside it once and answered the same
#: question twice.
INTAKE = f"""
<div class="dropbox" id="dropbox">
  <div class="dropbox-in">
    {pixel_scene("dataset")}
    <h2 class="dropbox-h">Drop a dataset here</h2>
    <div class="dropbox-btns">
      <button data-act="choose">Choose a file</button>
      <button class="ghost" data-act="hf">Hugging Face</button>
    </div>
    <div class="file-formats" aria-label="Supported file formats">
      <span>JSONL</span><span>NDJSON</span><span>JSON</span><span>CSV</span><span>TSV</span>
    </div>
    <p class="note">Your file is copied into this workspace. The original stays untouched.</p>
  </div>
</div>
<input type="file" id="filepick" accept=".jsonl,.ndjson,.json,.csv,.tsv" style="display:none">

<div class="panel" id="hfpane" style="display:none">
  <div class="row" style="grid-template-columns:1fr auto">
    <div><label for="hfid">Dataset id</label>
      <input id="hfid" placeholder="stanfordnlp/imdb"></div>
    <div style="align-self:end"><button data-act="splits">Find the splits</button></div>
  </div>
  <div id="hfsplits"></div>
  <p class="note"><b>This is the one outbound request the app makes</b>, and only when you ask
  for it. The rows are written to a local file and everything after that treats it as what it
  is: a file here.</p>
</div>

"""

#: Where the rows, the distribution, the checks and the editor land. It sits
#: below the grid because it is the deepest surface in the app and does not fit
#: in a square.
DETAIL = """
<dialog id="datasheet" class="notice sheet" aria-label="Dataset detail">
  <div class="notice-in">
    <nav class="sheet-tabs">
      <button type="button" class="tab on" data-sheet="quality">Quality</button>
      <button type="button" class="tab" data-sheet="rows">Rows</button>
    </nav>
    <div class="sheet-panel" id="sheet-quality"></div>
    <div class="sheet-panel" id="sheet-rows" hidden></div>
    <form method="dialog"><button class="ghost" value="close">Close</button></form>
  </div>
</dialog>"""



CSS = """
/* Substituted into the layout, never formatted by it: braces stay single. */
.dropbox { border:2px dashed var(--rule); border-radius:10px; background:var(--sky);
           padding:34px 24px; text-align:center; transition:border-color .15s, background .15s; }
.dropbox:hover { border-color:var(--accent); }
body.dragging .dropbox { border-color:var(--accent); background:var(--accent-soft); }
.dropbox-in { max-width:480px; margin:0 auto; }
.dropbox-h { font-size:19px; font-weight:600; margin:0 0 4px; color:var(--ink);
             text-transform:none; letter-spacing:0; }
.dropbox-btns { display:flex; gap:10px; justify-content:center; margin:16px 0 14px; }
.dropbox .note { margin:0; }
.dropnote { display:none; position:fixed; inset:0; z-index:50; place-items:center;
            background:var(--sky); opacity:.96; font-size:20px; font-weight:600;
            color:var(--accent); border:3px dashed var(--accent); }
body.dragging .dropnote { display:grid; }
"""
