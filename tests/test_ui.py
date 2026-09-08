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
from pathlib import Path

import pytest

from moons_dont_talk import ui

TESTS_DIR = Path(__file__).resolve().parent

CRLF = chr(13) + chr(10)
BLANK_LINE = (CRLF + CRLF).encode()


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

    session = ui.Session(work_dir=tmp_path)
    # Port 0 lets the OS assign, and the server holds it from that moment. Asking
    # for a free port first and binding second leaves a window in which another
    # test takes the same number, which is what made this file flaky.
    httpd = ui.App(("127.0.0.1", 0), ui.Handler, session)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):                       # wait for the socket to answer
        try:
            urllib.request.urlopen(base + "/dataset", timeout=5).read()
            break
        except OSError:
            time.sleep(0.05)
    yield base, tmp_path
    httpd.shutdown()
    httpd.server_close()


def get(base: str, path: str) -> str:
    return urllib.request.urlopen(base + path, timeout=30).read().decode("utf-8")


def post(base: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(base + path, data=data,
                                 headers={"content-type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read())


def await_run(base: str, timeout: float = 120.0) -> dict:
    """Poll the run status until it stops, the way the page does."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = json.loads(urllib.request.urlopen(base + "/api/train/status", timeout=30).read())
        if st["done"]:
            return st
        time.sleep(0.25)
    raise AssertionError("the run never finished")


def await_gate(base: str, timeout: float = 120.0) -> dict:
    """The gate runs on a thread now, because the full one launches a trainer."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = json.loads(get(base, "/api/gate/status"))
        if j.get("done"):
            return j
        time.sleep(0.25)
    raise AssertionError("the gate never finished")


def test_every_stage_renders_and_the_sidebar_lists_all_five(app):
    base, _ = app
    for slug, title, _ in ui.STAGES:
        page = get(base, f"/{slug}")
        assert "<!doctype html>" in page.lower()
        assert "</aside>" in page, f"{slug} lost the sidebar"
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


# Looking at a dataset moved out of the browser and into `mdt data`, where the
# agent works. The reading and the judging are the same code; only the caller
# changed, so these call it directly.
def read(tmp, name):
    info = ui.read_rows(tmp / name)
    if info.get("ok"):
        info["checks"] = ui.quick_checks(info, tmp / name)
    return info


def test_reading_a_real_file(app):
    _base, tmp = app
    r = read(tmp, "train.jsonl")

    assert r["ok"], r
    assert r["rows_seen"] == 120
    assert r["exact_count"] is True
    assert set(r["columns"]) == {"text", "label"}
    assert len(r["preview"]) == ui.PREVIEW_ROWS
    ids = {c["check"]: c["status"] for c in r["checks"]}
    assert ids["rows-present"] == "PASS"
    assert ids["columns-present"] == "PASS"
    assert ids["rows-parse"] == "PASS"
    # the full battery is dinostomp's job and this says so rather than implying it ran
    assert ids["dinostomp"] == "UNAVAILABLE"


def test_a_missing_file_is_an_answer_not_a_stack_trace(app):
    _base, tmp = app
    r = read(tmp, "nope.jsonl")
    assert r["ok"] is False
    assert "no such file" in r["error"]


def test_a_malformed_row_is_reported_rather_than_swallowed(app):
    _base, tmp = app
    (tmp / "bad.jsonl").write_text('{"text":"fine"}\n{"text": broken\n', encoding="utf-8")
    r = read(tmp, "bad.jsonl")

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
    assert post(base, "/api/gate", {"full": False})["ok"]
    r = await_gate(base)

    assert r["ok"], r
    assert r["verdict"] in ("PASS", "WARN", "FAIL")
    ids = {c["check_id"] for c in r["checks"]}
    assert "data-train-present" in ids
    assert "config-max-steps" in ids
    assert "checks" in r["coverage"]
    # grouped by phase, so a reader sees what kind of check each one is
    titles = [p["title"] for p in r["phases"]]
    assert ui.PHASE_TITLES["plan"] in titles
    assert r["receipt"] is None, "the quick pass writes no receipt"


def test_the_full_gate_launches_the_trainer_and_writes_a_receipt(app):
    """The quick pass reads files. The full gate runs the thing, proves the
    checkpoint restores in a fresh process, and issues a receipt. That is the
    difference the page offers, so it is the difference the test checks."""
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "dataset": "train.jsonl",
        "params": '{"batches_per_epoch": 10}',
    })
    assert post(base, "/api/gate", {"full": True})["ok"]
    r = await_gate(base)

    assert r["ok"], r
    assert r["full"] is True
    ids = {c["check_id"] for c in r["checks"]}
    assert "canary-finite-loss" in ids, "the canary should have actually run"
    assert "checkpoint-restore" in ids, "a fresh process should have restored the checkpoint"
    assert r["receipt"] and r["receipt"].startswith("mdt_")
    titles = [p["title"] for p in r["phases"]]
    assert ui.PHASE_TITLES["canary"] in titles
    assert ui.PHASE_TITLES["checkpoint"] in titles


def test_two_gates_at_once_are_refused(app):
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "dataset": "train.jsonl",
        "params": '{"batches_per_epoch": 10}',
    })
    post(base, "/api/gate", {"full": True})
    second = post(base, "/api/gate", {"full": True})
    assert second["ok"] is False and "already running" in second["error"]
    await_gate(base)


def test_trainers_are_found_by_reading_the_files_not_importing_them(app):
    """Listing what is in a directory must not execute what is in it."""
    base, tmp = app
    boom = [
        "from moons_dont_talk import Trainer",
        "raise SystemExit('importing this file would end the process')",
        "class Boom(Trainer):",
        "    pass",
    ]
    (tmp / "boom.py").write_text(chr(10).join(boom), encoding="utf-8")
    found = {t["spec"] for t in ui.find_trainers(tmp)}

    assert "trainers_for_tests:Counter" in found
    assert "trainers_for_tests:CrashOnce" in found
    # the module raises at import time, and we are still here


def test_a_running_job_can_be_stopped_and_keeps_its_checkpoint(app):
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Slow", "max_steps": 400, "batch": 1,
        "checkpoint_every": 2, "output_dir": "runs/t",
        "params": '{"batches_per_epoch": 400, "step_sleep": 0.05}',
    })
    assert post(base, "/api/train")["ok"]

    for _ in range(200):                       # let it get past a checkpoint
        st = json.loads(get(base, "/api/train/status"))
        if "step-4" in (st.get("checkpoints") or ""):
            break
        time.sleep(0.1)
    assert post(base, "/api/train/stop")["ok"]

    for _ in range(200):
        st = json.loads(get(base, "/api/train/status"))
        if st["done"]:
            break
        time.sleep(0.25)
    else:
        pytest.fail("the run did not stop")

    from moons_dont_talk.run import latest_checkpoint_dir
    found = latest_checkpoint_dir(tmp / "runs" / "t" / "mdt" / "run" / "ckpt")
    assert found is not None, "stopping should leave the last checkpoint behind"
    from moons_dont_talk import registry

    stopped = registry.scan(tmp)[0]
    assert "stopped" in get(base, f"/models/{stopped.receipt_id}")


def test_the_run_page_reports_the_numbers_worth_watching(app):
    """Clock, money, step, loss, gradient, checkpoints, and the stream.

    Everything else about a run is about a run that is over, and lives with the
    run in Models.
    """
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "params": '{"batches_per_epoch": 10}',
        "gpu_hourly_usd": "2.0",
    })
    assert post(base, "/api/train")["ok"]
    st = await_run(base)

    assert st["done"] and st["error"] is None
    for label in ("Elapsed", "Cost", "Step", "Loss", "Gradient", "Checkpoints"):
        assert label in st["ticker"], f"{label} is not on the ticker"

    assert "<svg" in st["charts"], "the loss curve should be drawn"
    assert "polyline" in st["charts"]

    # the terminal carries the trainer's steps and the supervisor's decisions,
    # in one stream, the way a shell shows them
    assert "step " in st["stream"] and "loss " in st["stream"]
    assert "[mdt]" in st["stream"], "the supervisor's lines are cut into it"
    assert "Gate cleared" in st["stream"]


def test_the_gate_says_so_when_there_is_no_config_yet(app):
    base, _ = app
    r = post(base, "/api/gate", {"full": False})
    assert r["ok"] is False
    assert "no config" in r["error"]


def test_a_finished_run_is_read_in_models_not_on_the_run_page(app):
    """The run page is for a run that is happening.

    A finished run's checks, receipt and verification are things you read
    afterwards, deliberately, so they live with the run in Models.
    """
    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "params": '{"batches_per_epoch": 10}',
    })
    assert post(base, "/api/train")["ok"]
    status = await_run(base)
    assert status["error"] is None, status["error"]

    run_page = get(base, "/run")
    for gone in ("Verify the receipt", "Open the dashboard", "Every check"):
        assert gone not in run_page, f"{gone} is still on the run page"

    from moons_dont_talk import registry

    model = registry.scan(tmp)[0]
    detail = get(base, f"/models/{model.receipt_id}")
    assert "run-completed" in detail
    assert "checkpoint(s)" in detail and "newest at step 20" in detail, (
        "what was actually saved"
    )
    assert "Verify this receipt" in detail
    assert "describe runs, not quality" in get(base, "/models")


def test_class_distribution_is_counted_over_the_whole_file(app):
    """Not the preview. A balance number computed from the first 25 rows would
    be worse than none, because it looks authoritative."""
    _base, tmp = app
    rows = ["flower"] * 60 + ["receipt"] * 30 + ["rock"] * 8 + ["label"] * 2
    (tmp / "classes.jsonl").write_text(
        "\n".join(json.dumps({"text": f"r{i}", "label": lab}) for i, lab in enumerate(rows)) + "\n",
        encoding="utf-8")
    r = read(tmp, "classes.jsonl")

    dists = {d["column"]: d for d in r["distributions"]}
    assert "label" in dists
    label = dists["label"]
    assert label["distinct"] == 4
    assert label["counted"] == 100, "counted over the file, not the 25-row preview"
    by_value = {v["value"]: v for v in label["values"]}
    assert by_value["flower"]["count"] == 60
    assert abs(by_value["flower"]["pct"] - 60.0) < 0.01
    assert abs(by_value["label"]["pct"] - 2.0) < 0.01
    assert by_value["flower"]["rel"] == 1.0, "the biggest class is a full-width bar"
    assert label["values"][0]["value"] == "flower", "sorted by count, biggest first"
    # a 2% class is a real warning, not a rounding artifact
    assert {c["check"]: c["status"] for c in r["checks"]}["class-balance"] == "WARN"


def test_a_column_of_unique_values_is_not_a_class(app):
    _base, tmp = app
    (tmp / "ids.jsonl").write_text(
        "\n".join(json.dumps({"id": f"row-{i}", "split": "train"}) for i in range(200)) + "\n",
        encoding="utf-8")
    r = read(tmp, "ids.jsonl")

    cols = {d["column"] for d in r["distributions"]}
    assert "id" not in cols, "200 distinct ids is not a class distribution"
    assert "split" not in cols, "one distinct value is not a distribution either"


def test_an_imported_config_blocks_until_a_person_approves_it(app):
    """The whole point of the review stage: an agent can write the job, but it
    does not run until someone reads it."""
    from moons_dont_talk import approval

    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "params": '{"batches_per_epoch": 10}',
    })
    cfg_path = tmp / "mdt.yaml"
    approval.record_import(cfg_path, by="an agent", note="written by a machine")

    # Run becomes the review screen: approval stands in front of the button
    # it protects, rather than a page away from it.
    page = get(base, "/run")
    assert "NEEDS REVIEW" in page
    assert "an agent" in page
    assert "written by a machine" in page
    assert "Approve this run" in page

    # and the run refuses
    from moons_dont_talk.config import load_config
    from moons_dont_talk.run import run_training
    blocked = run_training(load_config(cfg_path), with_gate=True, on_line=lambda _: None)
    assert blocked.attempts == []
    assert {f.check_id: f.status for f in blocked.findings}["run-approval"] == "FAIL"

    # approve through the app
    r = post(base, "/api/approve", {"by": "alex"})
    assert r["ok"] and len(r["sha"]) == 64
    assert approval.status(cfg_path).state == approval.APPROVED

    ran = run_training(load_config(cfg_path), with_gate=True, on_line=lambda _: None)
    assert ran.steps_done == 20
    assert {f.check_id: f.status for f in ran.findings}["run-approval"] == "PASS"


def test_editing_one_number_after_approval_voids_it(app):
    """An approval that survives an edit is a rubber stamp."""
    import yaml
    from moons_dont_talk import approval

    base, tmp = app
    post(base, "/api/config", {
        "trainer": "trainers_for_tests:Counter", "max_steps": 20, "batch": 1,
        "checkpoint_every": 5, "output_dir": "runs/t", "params": "{}",
        "max_cost_usd": "5", "gpu_hourly_usd": "2.5",
    })
    cfg_path = tmp / "mdt.yaml"
    approval.record_import(cfg_path, by="an agent")
    post(base, "/api/approve", {"by": "alex"})
    assert approval.status(cfg_path).state == approval.APPROVED

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["requirements"]["max_cost_usd"] = 500          # the classic quiet edit
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    st = approval.status(cfg_path)
    assert st.state == approval.STALE
    assert st.blocks_run
    assert "changed after it was approved" in st.detail


def test_a_page_arrives_whole_however_big_it_is(app):
    """Pages passed 64 KB in v0.10.0 and started arriving cut off.

    The socket is driven directly rather than through urllib, because this is a
    delivery failure and not a handler failure: the status line is 200, the
    content-length is right, and the body is short. Repeated because it is
    intermittent, roughly one request in twenty before the fix.
    """
    base, _ = app
    port = int(base.rsplit(":", 1)[1])
    request = "GET /{}" + " HTTP/1.1" + CRLF + "Host: x" + CRLF + "Connection: close" + CRLF + CRLF

    for _ in range(12):
        for slug, _title, _blurb in ui.STAGES:
            with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
                c.sendall(request.format(slug).encode("utf-8"))
                chunks = []
                while True:
                    piece = c.recv(65536)
                    if not piece:
                        break
                    chunks.append(piece)

            head, _, body = b"".join(chunks).partition(BLANK_LINE)
            declared = next(int(line.split(b":")[1]) for line in head.split(CRLF.encode())
                            if line.lower().startswith(b"content-length:"))
            assert len(body) == declared, (
                f"/{slug} promised {declared} bytes and delivered {len(body)}"
            )
            assert body.rstrip().endswith(b"</html>"), f"/{slug} ends mid-page"
