"""Three pages, and only one of them is a run.

The app was a five stage wizard, then four record categories, and is now the two
things a browser is actually for: the run happening in front of you, and every
run that happened. Setting a job up is the agent's half, in a terminal, before
anybody opens a page. See AGENTS.md and docs/RESPEC.md.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from moons_dont_talk import ui

#: Everything the app used to be a wizard for. None of these URLs may 404.
RETIRED = ["dataset", "data", "setup", "plan", "preflight", "training", "after", "result"]


@pytest.fixture()
def app(tmp_path):
    """A live server on an empty workspace: nothing has been done here at all."""
    session = ui.Session(work_dir=tmp_path)
    httpd = ui.App(("127.0.0.1", 0), ui.Handler, session)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    for _ in range(50):
        try:
            urllib.request.urlopen(base + "/run", timeout=5).read()
            break
        except OSError:
            time.sleep(0.05)
    yield base
    httpd.shutdown()
    httpd.server_close()


def get(base: str, path: str) -> str:
    return urllib.request.urlopen(base + path, timeout=30).read().decode("utf-8")


def test_the_app_is_a_run_and_a_library(tmp_path):
    assert [slug for slug, _, _ in ui.STAGES] == ["run"]
    assert [slug for slug, _, _ in ui.SIDE_PAGES] == ["models", "guide"]


def test_every_page_opens_on_an_untouched_workspace(app):
    """No config, no dataset, no run. All three still answer."""
    for slug in ("run", "models", "guide"):
        page = get(app, f"/{slug}")
        assert "</aside>" in page, f"/{slug} lost the sidebar"
        assert "Traceback" not in page, f"/{slug} rendered an error"
        assert 'href="/run"' in page and 'href="/models"' in page


def test_every_page_the_wizard_had_lands_on_the_run(app):
    """Eight URLs retired across three redesigns. None of them 404s."""
    for old in RETIRED:
        opened = urllib.request.urlopen(f"{app}/{old}", timeout=30)
        assert opened.status == 200
        assert opened.url.endswith("/run"), f"/{old} landed at {opened.url}"
    assert set(ui.RENAMED) == set(RETIRED)


def test_the_root_opens_on_the_run(app):
    assert urllib.request.urlopen(app + "/", timeout=30).url.endswith("/run")


def test_nothing_in_the_sidebar_says_wait(tmp_path):
    """The waiting state and its explanations are gone, not merely hidden."""
    page = ui.layout("run", "<h1>x</h1>", ui.Session(work_dir=tmp_path))

    assert "waiting" not in page
    for phrase in ("pick a dataset first", "write the config first",
                   "the gate has to pass first", "run it first"):
        assert phrase not in page


def test_the_sidebar_is_not_numbered(tmp_path):
    """"Step 4 of 5" is the framing that started this. The numerals went with it."""
    page = ui.layout("run", "<h1>x</h1>", ui.Session(work_dir=tmp_path))

    assert "Stage 0" not in page and " / 05" not in page
    nav = re.search(r"<nav aria-label=\"Record\">(.*?)</nav>", page, re.S)
    assert nav, "the record's nav should be identifiable"
    marks = re.findall(r'<span class="(?:num|tick)"[^>]*>([^<]*)</span>', nav.group(1))
    assert not any(m.strip().isdigit() for m in marks), f"the marks carry numbers: {marks}"


def test_a_mark_says_what_is_held_not_what_is_permitted(tmp_path):
    """The tick is a fact about the record: there is a run in it."""
    session = ui.Session(work_dir=tmp_path)
    assert not session.recorded("run")
    assert 'title="recorded"' not in ui.layout("run", "<h1>x</h1>", session)


# ---------------------------------------------------------------- guide, footer
def test_the_guide_is_reachable_and_is_not_a_run(app):
    page = get(app, "/guide")

    assert "<h1>Guide</h1>" in page
    assert "guide" not in [slug for slug, _, _ in ui.STAGES]
    assert 'href="/run"' in page, "and it still carries the nav"


def test_every_page_carries_the_footer_and_its_three_notices(app):
    for slug in ("run", "models", "guide"):
        page = get(app, f"/{slug}")
        assert 'class="site-foot"' in page, f"/{slug} has no footer"
        for notice in ("privacy", "license", "terms"):
            assert f'data-notice="{notice}"' in page, f"/{slug} is missing {notice}"
            assert f'id="notice-{notice}"' in page


def test_the_privacy_notice_only_claims_what_the_app_actually_does(app):
    """Every claim in it is one a test keeps."""
    from moons_dont_talk.pages_guide import NOTICES

    _title, body = NOTICES["privacy"]
    assert "127.0.0.1" in body
    assert "no telemetry" in body.lower()
    assert "Hugging Face" in body, (
        "where the fetch went has to be said, not left for someone to wonder about"
    )

    page = get(app, "/guide")
    for forbidden in ("http://", "https://", "//cdn"):
        assert forbidden not in page, f"the guide references {forbidden}"


def test_nothing_the_served_app_imports_can_reach_the_network():
    """The privacy notice says this, so it has to be true and stay true.

    The app used to fetch datasets from Hugging Face and named that as its one
    outbound request. The fetch moved to `mdt data --hf`, a command a person
    types, so the served app now has no network path at all. Claiming less
    privacy than the code has is a smaller sin than claiming more, but both are
    the notice disagreeing with the program.
    """
    import inspect

    from moons_dont_talk import attach, dashboard, pages_guide, pages_workflow
    from moons_dont_talk import registry, theme, ui, ui_style

    served = [ui, ui_style, pages_guide, pages_workflow, attach, registry,
              dashboard, theme]
    reaching = (
        "urllib.request", "urllib.error", "urlopen", "urlretrieve",
        "http.client", "httplib", "requests.", "import requests",
        "socket.create_connection", "ftplib", "smtplib", "telnetlib",
    )
    offenders = []
    for module in served:
        source = inspect.getsource(module)
        for needle in reaching:
            if needle in source:
                offenders.append(f"{module.__name__}: {needle}")
    assert not offenders, (
        "the served app can reach the network, and the privacy notice says it "
        f"cannot: {offenders}"
    )


def test_the_privacy_notice_is_not_the_old_promise(app):
    """It used to name a Hugging Face fetch as the one thing that leaves."""
    from moons_dont_talk.pages_guide import NOTICES

    _title, body = NOTICES["privacy"]
    assert "<b>Nothing.</b>" in body, "the app makes no outbound request at all now"
    assert "mdt data --hf" in body, "and it says where the fetch went"
    assert "It is not in this app" in body
