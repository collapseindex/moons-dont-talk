"""Every page's JavaScript must parse.

A single syntax error stops the whole script, so one bad character makes every
button on a page do nothing while the server still returns 200 and the tests
still pass. That happened: a `\'` inside an inline onclick collapsed because the
surrounding Python string was not raw, and it shipped.

These tests run node when node is present. When it is not, they still check the
things a parser would have caught in that specific case.
"""

from __future__ import annotations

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
        "dataset": ui.page_dataset(s),
        "setup": ui.page_setup(s),
        "preflight": ui.page_preflight(s),
        "training": ui.page_training(s),
        "after": ui.page_after(s),
        "models": ui.page_models(s),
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


def test_the_drop_box_is_the_way_in(work):
    page = ui.page_dataset(ui.Session(work_dir=work))
    assert 'id="dropbox"' in page
    assert 'data-act="choose"' in page, "Browse"
    assert 'data-act="hf"' in page, "Hugging Face"
    assert "Drop a dataset here" in page
    # the old tab strip and the bare path field are gone from the front
    assert 'id="t-local"' not in page and 'id="t-hf"' not in page
    assert page.index('id="dropbox"') < page.index('id="hereblock"'), (
        "the box comes first; browsing the working directory is the fallback"
    )
