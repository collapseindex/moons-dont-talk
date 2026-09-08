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
  else if (act === 'reset') { ev.preventDefault(); render(); }
  else if (act === 'choose') { ev.preventDefault(); $('filepick').click(); }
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
  const out = $('out');
  const f = files[0];
  out.innerHTML = '<div class="panel">copying ' + esc(f.name) + ' into the working directory…</div>';
  const text = await f.text();
  const j = await post('/api/files/copy', {name: f.name, text: text});
  if (!j.ok) { out.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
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
  const out = $('out');
  out.innerHTML = '<div class="panel">downloading…</div>';
  const j = await post('/api/hf/fetch',
    {dataset: val('hfid'), config: sel[0], split: sel[1], n: +val('hfn')});
  if (!j.ok) { out.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
  $('hfpane').style.display = 'none';
  inspect(j.rel);
}

// ---- reading it
async function inspect(path) {
  if (!path) return;
  const out = $('out');
  out.innerHTML = '<div class="panel">reading…</div>';
  const j = await post('/api/dataset', {path: path});
  if (!j.ok) { out.innerHTML = '<div class="err">' + esc(j.error) + '</div>'; return; }
  LAST = j;
  EDITS = {delete: new Set(), set: {}};
  render();
}

function stat(k, v) {
  return '<div><label>' + k + '</label><div class="big" style="font-size:24px">' + v + '</div></div>';
}

function render() {
  const j = LAST;
  if (!j) return;
  EDITS = {delete: new Set(), set: {}};
  let h = '<h2>What is in it</h2><div class="panel"><div class="row">'
    + stat('Rows', j.rows_seen.toLocaleString() + (j.exact_count ? '' : '+'))
    + stat('Columns', j.columns.length)
    + stat('Size', (j.bytes / 1048576).toFixed(2) + ' MB') + '</div>'
    + '<p class="note mono">' + esc(j.path) + '</p></div>';

  if (j.distributions && j.distributions.length) {
    h += '<h2>Classes</h2>';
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

  h += '<h2>Quick checks</h2><div class="panel"><table><tbody>';
  for (const c of j.checks)
    h += '<tr><td class="st ' + c.status + '"><span class="dot"></span>' + c.status
      + '</td><td class="mono">' + esc(c.check) + '</td><td>' + esc(c.detail) + '</td></tr>';
  h += '</tbody></table><p style="margin:12px 0 0">' + BATTERY + '</p><div id="battery"></div></div>';

  h += '<h2>First ' + j.preview.length + ' rows</h2>'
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
  h += '<p><a href="/plan"><button>Next: the plan →</button></a></p>';
  $('out').innerHTML = h;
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


def script(battery_html: str, autoload: str) -> str:
    """The page script, with the two values the server decides."""
    return (
        "const BATTERY = " + _js_string(battery_html) + ";\n"
        + SCRIPT
        + (f"\ninspect({_js_string(autoload)});\n" if autoload else "")
    )


def _js_string(text: str) -> str:
    """A Python string as a JavaScript string literal, quoting done once, here."""
    import json as _json

    return _json.dumps(text)


def markup(dino_ok: bool, dino_note: str) -> str:
    """One box. Drop something on it, or press one of the two buttons in it.

    There is no second way in. A path field and a directory browser sat under
    this box and did what the box already does, so a person arriving at stage 1
    had to read two answers to one question."""
    return f"""<h1>Data</h1>
<p class="lede">Exactly what trained it. The rows, the columns, the class balance and the
checks they passed, kept as they were at the time so the rest of the record has something
to point at.</p>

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

<div id="out" aria-live="polite"></div>"""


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
