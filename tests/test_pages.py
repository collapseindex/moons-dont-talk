"""Every page's JavaScript must parse.

A single syntax error stops the whole script, so one bad character makes every
button on a page do nothing while the server still returns 200 and the tests
still pass. That happened: a `\'` inside an inline onclick collapsed because the
surrounding Python string was not raw, and it shipped.

These tests run node when node is present. When it is not, they still check the
things a parser would have caught in that specific case.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from moons_dont_talk import ui

TESTS_DIR = Path(__file__).resolve().parent
NODE = shutil.which("node")


def pages(work_dir: Path) -> dict[str, str]:
    s = ui.Session(work_dir=work_dir)
    out = {
        "plan": ui.page_plan(s),
        "preflight": ui.page_preflight(s),
        "run": ui.page_run(s),
        "result": ui.page_result(s),
        "models": ui.page_models(s),
        "guide": ui.page_guide(s),
    }
    return out


def scripts(html_text: str) -> list[str]:
    return re.findall(r"<script>(.*?)</script>", html_text, flags=re.S)


@pytest.fixture()
def work(tmp_path):
    shutil.copy(TESTS_DIR / "trainers_for_tests.py", tmp_path / "trainers_for_tests.py")
    (tmp_path / "train.jsonl").write_text('{"text":"a","label":1}\n', encoding="utf-8")
    return tmp_path


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_page_script_parses(work):
    """The check that would have caught the shipped bug."""
    for name, page in pages(work).items():
        for i, js in enumerate(scripts(page)):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                             encoding="utf-8") as fh:
                fh.write(js)
                path = fh.name
            try:
                proc = subprocess.run([NODE, "--check", path], capture_output=True, text=True)
            finally:
                Path(path).unlink(missing_ok=True)
            assert proc.returncode == 0, (
                f"{name} script {i} does not parse:\n{proc.stderr[:900]}"
            )


def test_no_page_uses_an_inline_event_handler(work):
    """Inline handlers are how the quoting bug happened: JavaScript inside an
    HTML attribute inside a Python string. Controls carry data-act instead and
    one delegated listener dispatches."""
    offenders = []
    for name, page in pages(work).items():
        for attr in ("onclick=", "oninput=", "onchange=", "onsubmit="):
            if attr in page:
                offenders.append(f"{name}: {attr}")
    assert not offenders, "inline handlers found: " + ", ".join(offenders)


def test_pages_render_without_a_config_or_a_dataset(work):
    """Every page has to survive being opened first, out of order."""
    for name, page in pages(work).items():
        assert page.lstrip().lower().startswith("<!doctype html>"), name
        assert "</aside>" in page, f"{name} lost the sidebar"
        assert "Traceback" not in page, f"{name} rendered an error"


def test_no_page_emits_a_doubled_brace_in_its_css(work):
    """CSS built in an f-string needs doubled braces; CSS substituted into one
    needs single. Getting it backwards emits literal {{ }} and silently voids
    the whole stylesheet, which is invisible until someone looks at the page."""
    import re

    for name, page in pages(work).items():
        for css in re.findall(r"<style>(.*?)</style>", page, flags=re.S):
            for token in ("{{", "}}"):
                assert token not in css, (
                    f"{name} emits a literal {token} in its CSS, so that block does nothing"
                )


def test_the_drop_box_is_the_only_way_in(work):
    """One question, one answer.

    Data has carried three intakes at various points: a tab strip, a path field
    with a directory browser, and the box. Each one that stays is another thing
    a person has to rule out before they can start. Only the box remains, and
    it is inside the Data square on Plan now.
    """
    page = ui.page_plan(ui.Session(work_dir=work))

    assert 'id="dropbox"' in page
    assert 'data-act="choose"' in page, "Choose a file"
    assert 'data-act="hf"' in page, "Hugging Face"
    assert "Drop a dataset here" in page

    for gone, what in [('id="t-local"', "the old tab strip"),
                       ('id="t-hf"', "the old tab strip"),
                       ('id="hereblock"', "the working-directory fallback"),
                       ('id="p"', "the path field"),
                       ('id="browser"', "the directory browser"),
                       ("dataset-guide", "the 01/02/03 strip")]:
        assert gone not in page, f"{what} is back on stage 1"


#: Words that may sit in an `animation:` shorthand without naming a keyframe set.
ANIMATION_KEYWORDS = {
    "none", "infinite", "normal", "reverse", "alternate", "alternate-reverse",
    "forwards", "backwards", "both", "running", "paused", "linear", "ease",
    "ease-in", "ease-out", "ease-in-out", "step-start", "step-end",
    "initial", "inherit", "unset", "revert",
}


def styles(html_text: str) -> list[str]:
    return re.findall(r"<style>(.*?)</style>", html_text, flags=re.S)


def test_every_animation_named_in_the_css_has_keyframes(work):
    """A name with no @keyframes behind it is ignored in silence.

    The element does not animate, the stylesheet stays valid, the page returns
    200, and nothing anywhere reports it. That is the same shape as the CSS the
    braces once voided: wrong, and invisible until someone watches the screen.
    """
    for name, page in pages(work).items():
        for css in styles(page):
            defined = set(re.findall(r"@keyframes\s+([\w-]+)", css))
            used = set()
            for value in re.findall(r"animation(?:-name)?\s*:([^;}]+)", css):
                for token in re.split(r"[,\s]+", value.strip()):
                    # a custom ident may lead with a hyphen, but "-1s" is a negative delay
                    if re.fullmatch(r"-?[A-Za-z_][\w-]*", token or ""):
                        used.add(token)
            missing = used - ANIMATION_KEYWORDS - defined
            assert not missing, (
                f"{name} asks for animation(s) that do not exist: {sorted(missing)}"
            )


def test_the_training_moon_moves_before_the_run_starts(work):
    """Waiting is a state, not a freeze.

    Every other moon in the app drifts on load. This one was animated only
    under [data-state="running"], so the page a person looks at longest, the
    one before they press start, was the single still frame in the app.
    """
    page = ui.page_run(ui.Session(work_dir=work))
    css = "\n".join(styles(page))

    assert 'data-state="idle"' in page, "the scene still starts idle"

    idle_moon = re.search(r"\.moon-scene \.moon-pal \{[^}]*animation:([\w-]+)", css)
    idle_star = re.search(r"\.moon-scene \.pixel-star \{[^}]*animation:([\w-]+)", css)
    assert idle_moon, "the idle moon does not animate"
    assert idle_star, "the idle stars do not sparkle"

    running = css.index('.moon-scene[data-state="running"] .moon-pal')
    assert idle_moon.start() < running, (
        "the running hop is declared first, so the idle drift overrides it and "
        "a run looks the same as waiting"
    )
    assert "moon-hop" in css[running:running + 120], "running lost its own motion"

    reduced = css.index("prefers-reduced-motion")
    assert ".moon-scene *" in css[reduced:], "reduced motion no longer stills the scene"


def test_every_phase_a_finding_can_carry_has_a_title(work):
    """A finding in a phase the page does not know about is never rendered.

    Preflight groups findings by PHASE_TITLES and drops anything else, so
    adding a check in a new phase produces a finding that runs, lands in the
    receipt, and is invisible on the page that exists to show it.
    """
    from moons_dont_talk import findings as F

    declared = {getattr(F, name) for name in dir(F) if name.startswith("PHASE_")}
    missing = declared - set(ui.PHASE_TITLES)
    assert not missing, f"phases with no title, so their checks never render: {sorted(missing)}"


def test_no_page_repeats_a_dom_id(work):
    """Two elements with one id means getElementById returns the wrong one.

    Data moving onto Plan put the dataset's output area next to the Output
    folder field, both called "out". The dataset preview, its checks and its
    errors would all have been written into a text input, silently.
    """
    from html.parser import HTMLParser

    class Ids(HTMLParser):
        def __init__(self, markup):
            super().__init__()
            self.seen = []
            self.feed(markup)

        def handle_starttag(self, tag, attrs):
            found = dict(attrs).get("id")
            if found:
                self.seen.append(found)

    for name, page in pages(work).items():
        seen = Ids(page).seen
        repeated = sorted({i for i in seen if seen.count(i) > 1})
        assert not repeated, f"{name} repeats: {repeated}"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_pages_scripts_all_run_together_in_one_scope(work):
    """Separate <script> blocks share one script scope.

    `node --check` parses each block alone, so it passes two blocks that both
    declare `esc` and cannot coexist. The browser refuses the second one and
    skips it whole: on Plan that killed the drop box, drag and drop, the file
    picker, the Hugging Face pane, the row editor and the battery, on a page
    that still returned 200 with every test green.

    This runs them the way a browser does, in order, in one context.
    """
    program = r"""
const vm = require('node:vm');
const scripts = JSON.parse(require('node:fs').readFileSync(process.argv[1], 'utf8'));
const el = () => new Proxy({dataset:{}, style:{}, classList:{add(){}, remove(){}},
  addEventListener(){}, querySelectorAll:()=>[], querySelector:()=>null,
  appendChild(){}, click(){}, focus(){}},
  {get:(t,k)=> k in t ? t[k] : '', set:(t,k,v)=>(t[k]=v,true)});
const context = vm.createContext({
  document:{body:el(), documentElement:el(), getElementById:()=>el(),
    querySelectorAll:()=>[], querySelector:()=>null, addEventListener(){},
    createElement:()=>el()},
  fetch:async()=>({ok:true, json:async()=>({})}),
  setTimeout(){}, clearTimeout(){}, setInterval(){}, clearInterval(){},
  localStorage:{getItem:()=>null, setItem(){}}, console});
context.window = context;
const failures = [];
scripts.forEach((source, i) => {
  try { vm.runInContext(source, context); }
  catch (e) { failures.push(`script ${i}: ${e.constructor.name}: ${e.message}`); }
});
if (failures.length) { console.error(failures.join('\n')); process.exitCode = 1; }
"""
    for name, page in pages(work).items():
        # through a file, not argv: a page's scripts are well past the length
        # Windows allows on a command line
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8") as fh:
            fh.write(json.dumps(scripts(page)))
            payload = fh.name
        try:
            result = subprocess.run([NODE, "-e", program, payload],
                                    capture_output=True, text=True, timeout=60)
        finally:
            Path(payload).unlink(missing_ok=True)
        assert result.returncode == 0, f"{name}:\n{result.stderr}"


def test_the_data_square_answers_after_a_drop(work):
    """The square is the confirmation, so the server has to render it.

    It used to fill a region below the grid and leave the square still saying
    "Drop a dataset here", so the only way to see that a drop had worked was to
    change page and come back.
    """
    from moons_dont_talk import pages_dataset as pd

    empty = pd.data_card({}, False, "not installed")
    assert 'id="data-card"' in empty, "the script replaces it by id"
    assert "Drop a dataset here" in empty

    loaded = pd.data_card(
        {"ok": True, "path": "/w/data/train.jsonl", "rel": "data/train.jsonl",
         "rows_seen": 240, "exact_count": True, "columns": ["text", "label"],
         "checks": [{"check": "rows-present", "status": "PASS"},
                    {"check": "dinostomp", "status": "UNAVAILABLE"}]},
        False, "not installed")

    assert 'id="data-card"' in loaded
    assert "Drop a dataset here" not in loaded, "an answered question stops being asked"
    assert "240" in loaded and "data/train.jsonl" in loaded
    for act in ("quality", "rows", "swap"):
        assert f'data-act="{act}"' in loaded


def test_running_the_battery_shows_up_on_the_square(work):
    """A check that HAS run must not keep reading as one that did not."""
    from moons_dont_talk import pages_dataset as pd

    base = {"ok": True, "path": "/w/train.jsonl", "rel": "train.jsonl",
            "rows_seen": 10, "columns": ["text"]}

    before = pd.data_card({**base, "checks": [
        {"check": "rows-present", "status": "PASS"},
        {"check": "dinostomp", "status": "UNAVAILABLE"}]}, True, "ok")
    assert "battery" not in before

    after = pd.data_card({**base, "checks": [
        {"check": "rows-present", "status": "PASS"},
        {"check": "dinostomp", "status": "WARN", "detail": "98 checks: 0 fail, 2 warn"}]},
        True, "ok")
    assert "battery 98 checks: 0 fail, 2 warn" in after
    assert 'class="WARN"' in after, "the line takes the colour of the loudest check"


def test_the_dataset_detail_is_a_sheet_not_a_page_below_the_grid(work):
    page = ui.page_plan(ui.Session(work_dir=work))

    assert 'id="datasheet"' in page and "<dialog" in page
    assert 'id="sheet-quality"' in page and 'id="sheet-rows"' in page
    assert 'id="dataset-detail"' not in page, "the region under the grid is gone"


def test_the_loss_chart_is_styled_wherever_it_is_drawn(work):
    """SVG has no useful defaults, so an unstyled chart is a black blob.

    `.area` and `.hit` fill solid black without rules, and `.line` needs
    `fill:none` to be a line at all. The rules existed and lived in the
    dashboard's own stylesheet, which the app never included, so the page a
    person watches during the run drew the chart in browser defaults.
    """
    from moons_dont_talk.dashboard import CHART_CSS
    from moons_dont_talk.ui_style import APP_CSS

    for rule in (".chart .area", ".chart .line", ".chart .hit", ".chart .grid"):
        assert rule in CHART_CSS, rule
        assert rule in APP_CSS, f"the app is missing {rule}"

    assert "fill:transparent" in CHART_CSS, "the hover targets must not paint"
    assert "fill:none" in CHART_CSS, "the line must not fill"

    page = ui.page_run(ui.Session(work_dir=work))
    css = "\n".join(styles(page))
    assert ".chart .hit" in css, "and it has to reach the page, not just the module"


def test_the_app_does_not_replay_the_chart_reveal_on_every_poll(work):
    """The run page redraws the chart every poll, so an entry animation there
    would restart a few times a second. The dashboard is opened once and keeps
    it."""
    from moons_dont_talk.dashboard import CHART_ANIMATION, CHART_CSS

    assert "@keyframes draw" in CHART_ANIMATION
    assert "@keyframes draw" not in CHART_CSS

    page = ui.page_run(ui.Session(work_dir=work))
    assert "@keyframes draw" not in "\n".join(styles(page))
