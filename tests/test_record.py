"""The five categories are a record, not a wizard.

The app used to march a person through Dataset, Setup, Preflight, Training,
After, locking each one until the previous finished. By the time somebody opens
this app the run has usually been prepared by an agent, so what they want is
what happened, in whatever order they want to ask. See docs/RESPEC.md.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from moons_dont_talk import ui

RECORD = ["data", "plan", "preflight", "run", "result"]


@pytest.fixture()
def app(tmp_path):
    """A live server on an empty workspace: nothing has been done here at all."""
    session = ui.Session(work_dir=tmp_path)
    httpd = ui.App(("127.0.0.1", 0), ui.Handler, session)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    for _ in range(50):
        try:
            urllib.request.urlopen(base + "/data", timeout=5).read()
            break
        except OSError:
            time.sleep(0.05)
    yield base
    httpd.shutdown()
    httpd.server_close()


def test_the_five_categories_are_the_record(tmp_path):
    assert [slug for slug, _, _ in ui.STAGES] == RECORD
    assert [title for _, title, _ in ui.STAGES] == [
        "Data", "Plan", "Preflight", "Run", "Result"]


def test_every_category_opens_on_an_untouched_workspace(app):
    """No dataset, no config, no run. All five still answer.

    A locked stage tells somebody to come back later. An empty one tells them
    what would fill it, which is the more useful of the two and the only one
    that makes sense when the work was done somewhere else.
    """
    for slug in RECORD:
        page = urllib.request.urlopen(f"{app}/{slug}", timeout=30).read().decode("utf-8")
        assert "</aside>" in page, f"/{slug} lost the sidebar"
        assert "Traceback" not in page, f"/{slug} rendered an error"
        for other in RECORD:
            assert f'href="/{other}"' in page, f"/{slug} does not link to /{other}"


def test_nothing_in_the_sidebar_says_wait(tmp_path):
    """The waiting state and its explanations are gone, not merely hidden."""
    page = ui.layout("data", "<h1>x</h1>", ui.Session(work_dir=tmp_path))

    assert "waiting" not in page
    assert "first</em>" not in page
    for phrase in ("pick a dataset first", "write the config first",
                   "the gate has to pass first", "run it first"):
        assert phrase not in page


def test_the_sidebar_is_not_numbered(tmp_path):
    """"Step 4 of 5" is the framing being removed, so the numerals go with it."""
    page = ui.layout("preflight", "<h1>x</h1>", ui.Session(work_dir=tmp_path))

    assert "Stage 0" not in page and " / 05" not in page

    # only the record's own nav; Models keeps its bullet and is not a step
    nav = re.search(r"<nav aria-label=\"Record\">(.*?)</nav>", page, re.S)
    assert nav, "the record's nav should be identifiable"
    marks = re.findall(r'<span class="(?:num|tick)"[^>]*>([^<]*)</span>', nav.group(1))

    assert len(marks) == len(RECORD), f"one mark per category: {marks}"
    assert not any(m.strip().isdigit() for m in marks), f"the marks carry numbers: {marks}"


def test_the_eyebrow_names_the_category_not_a_position(tmp_path):
    for slug, title, _ in ui.STAGES:
        page = ui.layout(slug, "<h1>x</h1>", ui.Session(work_dir=tmp_path))
        assert f'<div class="eyebrow">{title}</div>' in page


def test_a_mark_says_what_is_held_not_what_is_permitted(tmp_path):
    """The tick is a fact about the record: this category has something in it."""
    session = ui.Session(work_dir=tmp_path)
    assert not session.recorded("data")

    session.dataset = {"ok": True, "path": "train.jsonl"}
    assert session.recorded("data")
    assert not session.recorded("preflight"), "one category filling does not fill the next"

    page = ui.layout("plan", "<h1>x</h1>", session)
    assert page.count('title="recorded"') == 1


def test_the_wizards_urls_still_land_somewhere(app):
    """Renaming a page should not turn somebody's bookmark into a 404."""
    for old, new in ui.RENAMED.items():
        request = urllib.request.Request(f"{app}/{old}")
        opened = urllib.request.urlopen(request, timeout=30)
        assert opened.status == 200
        assert opened.url.endswith(f"/{new}"), f"/{old} landed at {opened.url}"


def test_the_root_opens_on_data(app):
    opened = urllib.request.urlopen(app + "/", timeout=30)
    assert opened.url.endswith("/data")
