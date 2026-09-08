"""The supervisor's decisions, as a record rather than as scrollback.

Every event here was already a decision made for a stated reason. The reason
was printed and scrolled away, and the numbers behind it were never written
down at all. These tests drive real runs and read the timeline back.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from moons_dont_talk import ui
from moons_dont_talk.config import load_config
from moons_dont_talk.run import Event, run_training

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "trainer": over.pop("trainer", "trainers_for_tests:Counter"),
            "max_steps": over.pop("max_steps", 20),
            "per_device_batch_size": 1,
            "checkpoint_every": over.pop("checkpoint_every", 5),
            "output_dir": "runs/t",
        },
        "run": {"max_restarts": over.pop("max_restarts", 0),
                "dashboard_every_s": 999, "backoff_s": 0},
        "requirements": {"min_free_disk_gb": 0.0},
        "economics": {"gpu_hourly_usd": 2.0},
        "params": over.pop("params", {"batches_per_epoch": 10}),
    }
    cfg.update(over)
    p = root / "mdt.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR))
    shutil.copy(TESTS_DIR / "trainers_for_tests.py", tmp_path / "trainers_for_tests.py")
    return tmp_path


def train(root: Path, **over):
    seen: list[Event] = []
    result = run_training(load_config(write_config(root, **over)), with_gate=True,
                          on_line=lambda _: None, on_event=seen.append)
    return result, seen


def kinds(result) -> list[str]:
    return [e.kind for e in result.events]


def one(result, kind: str) -> Event:
    matches = [e for e in result.events if e.kind == kind]
    assert matches, f"no {kind} event in {kinds(result)}"
    return matches[0]


def test_a_clean_run_records_what_it_did(workspace):
    result, _ = train(workspace)

    assert kinds(result)[:2] == ["gate-passed", "attempt-started"]
    assert kinds(result)[-1] == "finished"
    assert kinds(result).count("checkpoint") == 4, "one per checkpoint_every"
    assert all(e.level == "note" for e in result.events), "nothing went wrong"


def test_every_event_carries_the_evidence_behind_it(workspace):
    """A summary without its numbers is a log line with better punctuation."""
    result, _ = train(workspace)

    finished = one(result, "finished")
    assert finished.evidence["reached_step"] == 20
    assert finished.evidence["target_steps"] == 20
    assert finished.evidence["attempts"] == 1
    assert finished.evidence["cost_usd"] is not None

    started = one(result, "attempt-started")
    assert started.evidence["attempt"] == 1
    assert started.evidence["resuming_from"] is None
    assert "trainer_entry" in started.evidence["command"], (
        "the trainer itself is passed in the environment, so record the launcher"
    )

    ended = one(result, "attempt-ended")
    assert ended.evidence["exit_code"] == 0
    assert ended.evidence["started_at_step"] == 0
    assert ended.evidence["reached_step"] == 20


def test_a_checkpoint_is_timed_by_the_trainer_not_by_the_poller(workspace):
    """The supervisor reads telemetry in polls.

    Four checkpoints written over a minute arrive in one read, so using the
    read time would stack them at one instant and the timeline would be
    reporting the poller instead of the run.
    """
    result, _ = train(workspace)
    checkpoints = [e for e in result.events if e.kind == "checkpoint"]

    assert [e.step for e in checkpoints] == [5, 10, 15, 20]
    times = [e.at_s for e in checkpoints]
    assert times == sorted(times), "checkpoints in the order they were written"
    assert len(set(times)) > 1, "they did not all happen at the same instant"


def test_events_arrive_while_the_run_is_going(workspace):
    """The timeline is worth having during a run, not only afterwards."""
    result, streamed = train(workspace)

    assert [e.kind for e in streamed] == kinds(result)
    assert streamed[0] is result.events[0], "the same objects, not a copy at the end"


def test_the_events_are_in_the_receipt(workspace):
    """A receipt outlives the process. The decisions have to be in it."""
    result, _ = train(workspace)
    stored = result.receipt["canary"]["events"]

    assert [e["kind"] for e in stored] == kinds(result)
    assert stored[-1]["evidence"]["reached_step"] == 20
    assert all(set(e) >= {"at_s", "kind", "summary", "step", "level", "evidence"}
               for e in stored)


def test_a_refused_run_says_why_it_refused(workspace):
    """Nothing launched is still something that happened."""
    from moons_dont_talk import approval

    path = write_config(workspace)
    approval.record_import(path, by="an agent", note="written by a machine")
    result = run_training(load_config(path), with_gate=True, on_line=lambda _: None)

    refused = one(result, "approval-refused")
    assert refused.level == "fail"
    assert refused.evidence["imported"]
    assert "attempt-started" not in kinds(result), "it must not have launched"


def test_a_trainer_that_never_steps_is_not_retried_forever(workspace):
    """Two attempts with no progress is the job, not the machine.

    The supervisor already refused to loop on this. What it did not do was
    write down that it had decided, or on what grounds.
    """
    result, _ = train(workspace, trainer="trainers_for_tests:AlwaysCrashes",
                      max_restarts=5)

    assert any(e.level == "fail" for e in result.events), (
        f"giving up is a failure-level event: {kinds(result)}"
    )
    quit_kinds = {"not-the-machine", "no-checkpoint-to-resume", "restarts-exhausted"}
    assert quit_kinds & set(kinds(result)), (
        f"it should have said why it gave up: {kinds(result)}"
    )


def test_a_restart_records_where_it_resumed_from(workspace):
    """The r2-and-r3 case: a run dies partway and picks itself back up.

    Two of the three Moondream runs did exactly this, and the only trace was a
    line in a log that a person later had to reconstruct from memory.
    """
    result, _ = train(workspace, trainer="trainers_for_tests:CrashOnce",
                      max_restarts=2, checkpoint_every=5,
                      params={"batches_per_epoch": 10, "crash_at": 12,
                              "marker": str(workspace / "crashed.marker")})

    restart = one(result, "restarting")
    assert restart.level == "warn"
    assert restart.evidence["max_restarts"] == 2
    # An attempt that made progress earns the restart budget back, so this is
    # 0 here. The field is named for what it counts rather than for what a
    # reader might assume: it is not "restarts so far".
    assert restart.evidence["restarts_since_progress"] == 0
    assert restart.evidence["why"].startswith("exited")
    assert restart.evidence["checkpoint"], "which checkpoint it went back to"
    # `step` is a column on the event, not a fact buried in its evidence: the
    # timeline stamps every row with where in the run it happened.
    assert isinstance(restart.step, int) and 0 < restart.step < 20

    assert kinds(result).count("attempt-started") == 2
    second = [e for e in result.events if e.kind == "attempt-started"][1]
    assert second.evidence["resuming_from"], "the second attempt says it resumed"
    assert one(result, "finished").evidence["attempts"] == 2


def test_the_timeline_renders_with_its_evidence_hidden_until_asked(workspace):
    result, _ = train(workspace)
    html = ui.event_timeline(result.summary()["events"], "nothing here")

    assert html.count("<details") == len(result.events)
    assert "Run ended at step 20 of 20" in html
    assert "reached_step" in html, "the evidence is in the page, one click away"
    assert "00:" in html, "each row is stamped with when it happened"


def test_an_empty_timeline_says_so_rather_than_rendering_nothing(workspace):
    html = ui.event_timeline([], "Nothing yet.")
    assert "Nothing yet." in html
    assert "<details" not in html


# ---------------------------------------------------------------- the moon
def test_the_moon_measures_instability_rather_than_sensing_it():
    """A moon that changes colour on a feeling is a mood ring.

    Each of these is a threshold that already existed:
    `requirements.max_loss_blowup_factor` is in the config because of D-006, a
    loss that exploded 250x while staying finite and only earned a soft WARN.
    """
    import types

    from moons_dont_talk.ui import run_health

    class Fake:
        def __init__(self, losses, grads=()):
            self._c = list(enumerate(losses, 1))
            self.metrics = {"grad_norm": list(enumerate(grads, 1))}

        def curve(self):
            return self._c

    cfg = types.SimpleNamespace(
        requirements=types.SimpleNamespace(max_loss_blowup_factor=5.0))

    calm = run_health(Fake([2.0, 1.2, 0.8, 0.5]), cfg)
    assert calm["state"] == "ok"
    assert "no grad_norm" in calm["detail"], "and it says what it could not watch"

    blown = run_health(Fake([2.0, 0.5, 0.6, 6.1]), cfg)
    assert blown["state"] == "unstable"
    assert "12.2x" in blown["detail"] and "5x" in blown["detail"], (
        "the reason carries the number and the threshold it crossed"
    )

    nan = run_health(Fake([2.0, 0.5, float("nan")]), cfg)
    assert nan["state"] == "unstable" and "not a number" in nan["why"]

    spike = run_health(Fake([1.0, 0.9, 0.8, 0.8], grads=[1.0, 1.1, 0.9, 40.0]), cfg)
    assert spike["state"] == "unstable" and "gradient" in spike["why"]

    assert run_health(Fake([]), cfg)["state"] == "unknown", "no data is not calm"
    assert run_health(None, cfg)["state"] == "unknown"


def test_a_run_inside_its_envelope_is_never_called_unstable(workspace):
    """Against a real run, not a fixture."""
    from moons_dont_talk.config import load_config
    from moons_dont_talk.ui import run_health

    result, _ = train(workspace)
    cfg = load_config(workspace / "mdt.json")

    assert run_health(result, cfg)["state"] == "ok"
