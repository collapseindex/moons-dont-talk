"""The `mdt ui` app, driven the way a browser drives it.

Every test starts a real server on a free port, talks HTTP to it, and asserts on
what comes back. No mocking of the handler: the thing under test is the thing
that ships.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from moons_dont_talk import ui

TESTS_DIR = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def app(tmp_path, monkeypatch):
    """A live server on a free port, with a working directory of its own."""
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR))
    (tmp_path / "trainers_for_tests.py").write_text(
        (TESTS_DIR / "trainers_for_tests.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    rows = [{"text": f"row {i}", "label": i % 2} for i in range(120)]
    (tmp_path / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    ui.SESSION = ui.Session(work_dir=tmp_path)
    port = free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), ui.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):                       # wait for the socket to answer
        try:
            urllib.request.urlopen(base + "/dataset", timeout=1).read()
            break
        except OSError:
            time.sleep(0.05)
    yield base, tmp_path
    httpd.shutdown()
    httpd.server_close()


def get(base: str, path: str) -> str:
    return urllib.request.urlopen(base + path, timeout=10).read().decode("utf-8")


def post(base: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(base + path, data=data,
                                 headers={"content-type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read())


def test_every_stage_renders_and_the_sidebar_lists_all_five(app):
    base, _ = app
    for slug, title, _ in ui.STAGES:
        page = get(base, f"/{slug}")
        assert "<!doctype html>" in page.lower()
        assert f"</aside>" in page, f"{slug} lost the sidebar"
        for _, other, _ in ui.STAGES:
            assert other in page, f"{slug} does not link to {other}"
        assert "<svg" in page, f"{slug} lost the moon"


def test_the_app_makes_no_outbound_reference(app):
    """The promise is that nothing leaves the machine. A CDN link in the markup
    would break it silently, so it is asserted rather than trusted."""
    base, _ = app
    for slug, _, _ in ui.STAGES:
        page = get(base, f"/{slug}")
        for forbidden in ("http://", "https://", "//cdn", "src=\"//"):
            assert forbidden not in page, f"{slug} references {forbidden}"


def test_dataset_stage_reads_a_real_file(app):
    base, tmp = app
    r = post(base, "/api/dataset", {"path": "train.jsonl"})

    assert r["ok"], r
    assert r["rows_seen"] == 120
    assert r["exact_count"] is True
    assert set(r["columns"]) == {"text", "label"}
    assert len(r["preview"]) == ui.PREVIEW_ROWS
    ids = {c["check"]: c["status"] for c in r["checks"]}
    assert ids["rows-present"] == "PASS"
    assert ids["columns-present"] == "PASS"
    assert ids["rows-parse"] == "PASS"
    # the full battery is dinostomp's job and the page says so rather than implying it ran
    assert ids["dinostomp"] == "UNAVAILABLE"


def test_a_missing_file_is_an_answer_not_a_stack_trace(app):
    base, _ = app
    r = post(base, "/api/dataset", {"path": "nope.jsonl"})
    assert r["ok"] is False
    assert "no such file" in r["error"]


def test_a_malformed_row_is_reported_rather_than_swallowed(app):
    base, tmp = app
    (tmp / "bad.jsonl").write_text('{"text":"fine"}\n{"text": broken\n', encoding="utf-8")
    r = post(base, "/api/dataset", {"path": "bad.jsonl"})

    assert r["ok"] and r["rows_seen"] == 2
    assert r["malformed_in_preview"] == 1
    assert {c["check"]: c["status"] for c in r["checks"]}["rows-parse"] == "FAIL"


def test_setup_writes_a_config_the_loader_accepts(app):
    base, tmp = app
    r = post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "grad_accum": 1, "checkpoint_every": 5, "learning_rate": "2e-4", "seed": 0,
        "output_dir": "runs/t", "params": '{"batches_per_epoch": 10}',
        "max_hours": "1", "max_cost_usd": "5", "gpu_hourly_usd": "2.5",
        "dataset": "train.jsonl",
    })
    assert r["ok"], r
    written = Path(r["path"])
    assert written.exists()

    from moons_dont_talk.config import load_config
    cfg = load_config(written)
    assert cfg.train.trainer == "trainers_for_tests:Counter"
    assert cfg.train.max_steps == 20
    assert cfg.params["batches_per_epoch"] == 10
    assert cfg.requirements.max_cost_usd == 5.0


def test_preflight_runs_the_gate_against_the_written_config(app):
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "dataset": "train.jsonl",
        "params": "{}",
    })
    r = post(base, "/api/gate")

    assert r["ok"], r
    assert r["verdict"] in ("PASS", "WARN", "FAIL")
    ids = {c["check_id"] for c in r["checks"]}
    assert "data-train-present" in ids
    assert "config-max-steps" in ids
    assert "checks" in r["coverage"]


def test_the_gate_says_so_when_there_is_no_config_yet(app):
    base, _ = app
    r = post(base, "/api/gate")
    assert r["ok"] is False
    assert "no config" in r["error"]


def test_a_run_starts_finishes_and_the_after_page_shows_the_receipt(app):
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "dataset": "train.jsonl",
        "params": '{"batches_per_epoch": 10}',
    })
    assert post(base, "/api/train")["ok"]

    for _ in range(200):
        status = json.loads(get(base, "/api/train/status"))
        if status["done"]:
            break
        time.sleep(0.25)
    else:
        pytest.fail("the run never finished")

    assert status["error"] is None, status["error"]
    assert "<svg" in status["hero"], "the moon should be on the training page"

    after = get(base, "/after")
    assert "run-completed" in after
    assert "20" in after
    assert "mdt verify" in after, "the after page should point at the receipt check"
