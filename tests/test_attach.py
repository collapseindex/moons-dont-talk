"""Watching a run this process did not start.

`mdt run` goes in a terminal, in an agent's session, and the browser is opened
to watch it. That only works if the app can follow a run it never launched, so
these drive a real `mdt run` in a real subprocess and read it from outside.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from moons_dont_talk import attach as att
from moons_dont_talk import ui

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "trainer": over.pop("trainer", "trainers_for_tests:Slow"),
            "max_steps": over.pop("max_steps", 20),
            "per_device_batch_size": 1,
            "checkpoint_every": 5,
            "output_dir": "runs/t",
        },
        "run": {"max_restarts": 0, "dashboard_every_s": 999},
        "requirements": {"min_free_disk_gb": 0.0},
        "economics": {"gpu_hourly_usd": 2.0},
        "params": over.pop("params", {"batches_per_epoch": 10, "step_sleep": 0.05}),
    }
    cfg.update(over)
    p = root / "mdt.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.fixture()
def workspace(tmp_path):
    shutil.copy(TESTS_DIR / "trainers_for_tests.py", tmp_path / "trainers_for_tests.py")
    return tmp_path


def launch(root: Path) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=str(TESTS_DIR))
    return subprocess.Popen(
        [sys.executable, "-m", "moons_dont_talk.cli", "run",
         "-c", str(root / "mdt.json"), "--no-dashboard"],
        cwd=str(root), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_nothing_to_attach_to_is_an_answer(workspace):
    assert att.find_latest(workspace) is None
    assert att.attach(workspace) is None


def test_a_run_started_in_a_terminal_can_be_watched_from_outside(workspace):
    """The whole workflow rests on this."""
    write_config(workspace, max_steps=20)
    proc = launch(workspace)
    try:
        seen = []
        for _ in range(200):
            found = att.attach(workspace)
            if found:
                seen.append((found["result"].steps_done, found["running"]))
                if not found["running"] and found["result"].steps_done:
                    break
            time.sleep(0.2)
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()

    found = att.attach(workspace)
    assert found is not None, "the run left nothing to attach to"
    r = found["result"]

    assert r.steps_done == 20 and r.target_steps == 20
    assert len(r.losses) == 20, "every step it reported"
    assert sorted(set(r.checkpoints)) == [5, 10, 15, 20]
    assert not found["running"], "and it knows the run has ended"

    kinds = [e.kind for e in r.events]
    assert kinds[0] == "gate-passed" and kinds[-1] == "finished", (
        f"the supervisor's decisions come along too: {kinds}"
    )
    assert r.cost_usd is not None and r.wall_s > 0

    progressed = sorted({steps for steps, _ in seen})
    assert len(progressed) > 2, f"it should have been seen mid-run: {progressed}"
    assert any(running for _, running in seen), "and seen while it was still going"


def test_the_page_shows_a_run_it_did_not_start(workspace):
    """No Start button, so the status has to come from the files."""
    write_config(workspace, max_steps=10)
    proc = launch(workspace)
    try:
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()

    session = ui.Session(work_dir=workspace)
    httpd = ui.App(("127.0.0.1", 0), ui.Handler, session)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        st = json.loads(urllib.request.urlopen(base + "/api/train/status", timeout=30).read())
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert st["done"] and not st["running"]
    assert "Step" in st["ticker"] and "10" in st["ticker"]
    assert "step " in st["stream"] and "[mdt]" in st["stream"]
    assert "<svg" in st["charts"]


def test_stopping_a_run_it_did_not_start(workspace):
    """The page cannot signal a process it never launched, so it leaves a note
    where the supervisor already looks."""
    write_config(workspace, max_steps=400,
                 params={"batches_per_epoch": 10, "step_sleep": 0.05})
    proc = launch(workspace)
    try:
        for _ in range(200):                       # wait for it to be under way
            found = att.attach(workspace)
            if found and found["result"].steps_done > 3:
                break
            time.sleep(0.2)

        assert att.request_stop(workspace) is True
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()

    found = att.attach(workspace)
    r = found["result"]
    assert 0 < r.steps_done < 400, f"it stopped early, at {r.steps_done}"
    assert "asked to stop" in (r.stopped_reason or ""), r.stopped_reason
    assert any(e.kind == "stopped" for e in r.events)
