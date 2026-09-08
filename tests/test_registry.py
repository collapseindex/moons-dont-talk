"""The model tracker, built from real runs rather than fixtures.

Each test trains something small for real and then asks the registry what it
knows, because the whole claim of this page is that it reads back what actually
happened instead of keeping its own record.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from moons_dont_talk import registry
from moons_dont_talk.config import load_config
from moons_dont_talk.run import run_training

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "trainer": "trainers_for_tests:Counter",
            "max_steps": over.pop("max_steps", 20),
            "per_device_batch_size": 1,
            "checkpoint_every": over.pop("checkpoint_every", 5),
            "eval_every": over.pop("eval_every", 10),
            "output_dir": over.pop("output_dir", "runs/t"),
        },
        "run": {"max_restarts": 0, "dashboard_every_s": 999, "backoff_s": 0},
        "requirements": {"min_free_disk_gb": 0.0},
        "economics": {"gpu_hourly_usd": 2.0},
        "params": {"batches_per_epoch": 10},
        "model": over.pop("model", {"name": "tiny/counter", "revision": "abc123"}),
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
    return run_training(load_config(write_config(root, **over)),
                        with_gate=False, on_line=lambda _: None)


def test_a_finished_run_shows_up_as_a_model(workspace):
    result = train(workspace)
    models = registry.scan(workspace)

    assert len(models) == 1
    m = models[0]
    assert m.receipt_id == result.receipt["receipt_id"]
    assert m.kind == "run"
    assert m.trainer == "trainers_for_tests:Counter"
    assert m.model_name == "tiny/counter"
    assert m.steps == 20 and m.target_steps == 20
    assert m.finished and m.progress == 1.0
    assert m.last_loss is not None and m.last_loss < m.first_loss
    assert m.cost_usd is not None
    assert m.verdict in ("PASS", "WARN")
    assert m.engine_version


def test_the_registry_finds_the_weights_and_notices_when_they_go(workspace):
    """A receipt outlives its checkpoints. The page has to say which it is."""
    train(workspace)
    m = registry.scan(workspace)[0]

    assert m.weights_exist
    assert m.checkpoint_steps and max(m.checkpoint_steps) == 20
    assert m.checkpoint_bytes > 0
    assert m.checkpoint_dir and m.checkpoint_dir.exists()

    shutil.rmtree(m.checkpoint_dir)
    gone = registry.scan(workspace)[0]
    assert not gone.weights_exist
    assert gone.checkpoint_steps == []
    assert gone.receipt_id == m.receipt_id, "the run is still on the record"


def test_metrics_are_carried_with_final_low_and_high_but_no_best(workspace):
    """Whether high or low is better depends on the metric, and mdt does not
    know, so it records all three and claims nothing."""
    train(workspace, eval_every=5)
    m = registry.scan(workspace)[0]

    assert "value" in m.metrics, f"the trainer's evaluate() metric should survive: {m.metrics}"
    info = m.metrics["value"]
    assert set(info) >= {"final", "min", "max", "min_step", "max_step", "n"}
    assert info["min"] <= info["final"] <= info["max"]
    assert info["n"] >= 2
    assert "best" not in info


def test_several_runs_are_listed_newest_first_and_kept_distinct(workspace):
    a = train(workspace, max_steps=10, output_dir="runs/a")
    b = train(workspace, max_steps=20, output_dir="runs/b")
    models = registry.scan(workspace)

    assert len(models) == 2
    assert {m.receipt_id for m in models} == {a.receipt["receipt_id"], b.receipt["receipt_id"]}
    assert models[0].when >= models[1].when, "newest first"
    steps = {m.receipt_id: m.steps for m in models}
    assert steps[a.receipt["receipt_id"]] == 10
    assert steps[b.receipt["receipt_id"]] == 20


def test_a_gate_receipt_is_not_a_model(workspace):
    """A gate proves a job can start. It has not trained anything, and listing
    it as a model would be the page's first lie."""
    from moons_dont_talk.gate import run_gate

    cfg = load_config(write_config(workspace))
    run_gate(cfg, with_canary=False, write=True)

    assert registry.scan(workspace) == []
    assert len(registry.scan(workspace, runs_only=False)) == 1


def test_scanning_ignores_junk_and_survives_a_broken_receipt(workspace):
    train(workspace)
    (workspace / "notes.json").write_text('{"hello": "world"}', encoding="utf-8")
    (workspace / "x_receipt_bad.json").write_text("{ truncated", encoding="utf-8")
    (workspace / "empty_receipt_.json").write_text("", encoding="utf-8")

    models = registry.scan(workspace)
    assert len(models) == 1, "one real run, and nothing else counted"


def test_the_models_page_lists_the_run_and_links_to_it(workspace):
    from moons_dont_talk import ui

    result = train(workspace)
    s = ui.Session(work_dir=workspace)

    page = ui.page_models(s)
    assert "trainers_for_tests:Counter" in page
    assert result.receipt["receipt_id"] in page
    assert "describe runs, not quality" in page, "the page must not imply it ranks quality"

    detail = ui.page_model(s, result.receipt["receipt_id"])
    assert "tiny/counter" in detail
    assert "abc123" in detail, "the pinned revision is part of what the model is"
    assert "run-completed" in detail
    assert "Weights" in detail


def test_the_models_page_says_so_when_nothing_has_been_trained(workspace):
    from moons_dont_talk import ui

    page = ui.page_models(ui.Session(work_dir=workspace))
    assert "No run receipts in this workspace yet" in page
    assert "preflight check alone does not create a trained model" in page
    assert 'href="/run"' in page, "and it points at the one page there is"
