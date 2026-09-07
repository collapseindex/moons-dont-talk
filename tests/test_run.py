"""The supervised run, end to end, in a subprocess, on CPU, in seconds.

Every test here drives `mdt run` the way a user does: a config on disk, a
recipe imported by name into a fresh process, telemetry read back from the
file rather than from anything the loop remembers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moons_dont_talk.config import load_config
from moons_dont_talk.dashboard import dashboard_from_receipt
from moons_dont_talk.findings import FAIL, PASS, WARN
from moons_dont_talk.receipt import VALID, verify_receipt
from moons_dont_talk.run import latest_checkpoint_dir, run_training

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, recipe: str, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "recipe": recipe,
            "max_steps": over.pop("max_steps", 20),
            "per_device_batch_size": 1,
            "checkpoint_every": over.pop("checkpoint_every", 5),
            "eval_every": over.pop("eval_every", 0),
            "output_dir": "runs/t",
        },
        "run": {"max_restarts": over.pop("max_restarts", 2), "dashboard_every_s": 0.01, **over.pop("run", {})},
        "requirements": {"min_free_disk_gb": 0.0, **over.pop("requirements", {})},
        "economics": over.pop("economics", {"gpu_hourly_usd": 1.0}),
        "params": over.pop("params", {}),
    }
    cfg.update(over)
    path = root / "mdt.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    """A config directory that can import the test recipes, since the runner
    puts the config's directory on the child's path."""
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR) + ";" + str(TESTS_DIR / ".."))
    (tmp_path / "recipes_for_tests.py").write_text(
        (TESTS_DIR / "recipes_for_tests.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return tmp_path


def statuses(result):
    return {f.check_id: f.status for f in result.findings}


def test_run_completes_and_writes_a_receipt(workspace):
    cfg = load_config(write_config(workspace, "recipes_for_tests:Counter"))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    assert result.steps_done == 20
    assert len(result.losses) == 20
    assert result.losses[-1][1] < result.losses[0][1]
    st = statuses(result)
    assert st["run-completed"] == PASS
    assert st["run-restarts"] == PASS
    assert st["run-loss-finite"] == PASS
    assert st["run-loss-trend"] == PASS
    assert result.receipt is not None
    assert result.receipt["kind"] == "run"
    assert Path(result.receipt_path).exists()


def test_a_killed_process_resumes_from_its_checkpoint(workspace):
    """The point of checkpoints. The recipe is killed with os._exit at step 12,
    which leaves no exception to catch, and the run has to finish anyway."""
    cfg = load_config(write_config(
        workspace,
        "recipes_for_tests:CrashOnce",
        params={"crash_at": 12, "marker": str(workspace / "crashed.marker")},
    ))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    assert (workspace / "crashed.marker").exists(), "the recipe never crashed; the test proves nothing"
    assert len(result.attempts) == 2
    assert result.attempts[0].exit_code != 0
    assert result.steps_done == 20
    st = statuses(result)
    assert st["run-completed"] == PASS
    assert st["run-restarts"] == WARN  # it finished, but the restart is on the record


def test_a_recipe_that_always_crashes_gives_up_and_says_so(workspace):
    cfg = load_config(write_config(workspace, "recipes_for_tests:AlwaysCrashes", max_restarts=1))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    st = statuses(result)
    assert st["run-completed"] == FAIL
    assert result.steps_done == 0
    assert result.receipt is not None, "a failed run still gets a receipt"
    assert result.receipt["verdict"] == FAIL


def test_empty_batches_fail_rather_than_hang(workspace):
    cfg = load_config(write_config(workspace, "recipes_for_tests:NoBatches", max_restarts=0))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    assert statuses(result)["run-completed"] == FAIL
    assert result.steps_done == 0


def test_rerunning_a_finished_run_does_nothing_and_says_so(workspace):
    path = write_config(workspace, "recipes_for_tests:Counter")
    first = run_training(load_config(path), with_gate=False, on_line=lambda _: None)
    assert first.steps_done == 20

    second = run_training(load_config(path), with_gate=False, on_line=lambda _: None)
    assert second.steps_done == 20
    assert second.attempts == []
    detail = [f.detail for f in second.findings if f.check_id == "run-completed"][0]
    assert "nothing to do" in detail


def test_cost_limit_stops_the_run(workspace):
    """A budget that is already blown before the first step: the run must stop
    itself rather than report a projection nobody reads."""
    cfg = load_config(write_config(
        workspace,
        "recipes_for_tests:Counter",
        max_steps=100000,
        params={"batches_per_epoch": 100000},
        economics={"gpu_hourly_usd": 100000.0},
        requirements={"min_free_disk_gb": 0.0, "max_cost_usd": 0.01},
    ))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    assert result.stopped_reason is not None
    assert "cost limit" in result.stopped_reason
    assert statuses(result)["run-completed"] == WARN
    assert result.steps_done < 100000


def test_keep_last_prunes_old_checkpoints(workspace):
    cfg = load_config(write_config(
        workspace, "recipes_for_tests:Counter", max_steps=20, checkpoint_every=5, run={"keep_last": 2},
    ))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    ckpt_dir = Path(cfg.output_dir) / "mdt" / "run" / "ckpt"
    kept = sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir())
    assert len(kept) <= 2, f"keep_last: 2 should prune, found {kept}"
    assert latest_checkpoint_dir(ckpt_dir)[0] == 20
    assert result.steps_done == 20


def test_dashboard_is_standalone_and_has_the_run_in_it(workspace):
    cfg = load_config(write_config(workspace, "recipes_for_tests:Counter", eval_every=10))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    html = Path(result.dashboard_path).read_text(encoding="utf-8")
    assert "<svg" in html and "polyline" in html, "the loss chart should be inline SVG"
    assert "run-completed" in html
    assert "20 / 20" in html or "20</dd>" in html or "20 " in html
    # the promise the README makes: nothing is fetched when this file is opened
    for forbidden in ("http://", "https://", "<script"):
        assert forbidden not in html, f"dashboard must be self-contained, found {forbidden}"


def test_a_run_receipt_verifies_against_itself(workspace):
    """D-007: the first run receipt failed its own verify because `kind` was
    added to the body after the digest was taken. A receipt that is born
    invalid is worse than no receipt, so this is checked directly."""
    cfg = load_config(write_config(workspace, "recipes_for_tests:Counter"))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    assert result.receipt["kind"] == "run"
    assert verify_receipt(result.receipt_path).status == VALID


def test_dash_rebuilds_the_page_from_a_receipt(workspace):
    cfg = load_config(write_config(workspace, "recipes_for_tests:Counter"))
    result = run_training(cfg, with_gate=False, on_line=lambda _: None)

    out = dashboard_from_receipt(result.receipt_path, workspace / "rebuilt.html")
    html = out.read_text(encoding="utf-8")
    assert "run-completed" in html
    assert "polyline" in html, "the curve should come back from the telemetry the receipt names"


def test_the_gate_blocks_a_run_before_anything_launches(workspace):
    cfg = load_config(write_config(
        workspace,
        "recipes_for_tests:Counter",
        data={"train": "missing.jsonl"},
    ))
    result = run_training(cfg, with_gate=True, on_line=lambda _: None)

    assert result.attempts == []
    assert statuses(result)["run-gate"] == FAIL
    assert result.steps_done == 0
