"""Ancestry and the diff between two runs.

The acceptance test for this feature is section 5.5 of the Moondream card
reader report ("What each run taught"). Every finding in it is a comparison
between two runs, and producing it took a person reading six result files by
hand. If the diff cannot answer those questions off the receipts alone, it is
not finished. See docs/RESPEC.md.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from moons_dont_talk import registry, ui
from moons_dont_talk.config import load_config
from moons_dont_talk.run import run_training

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, **over) -> Path:
    lineage = dict(over.pop("lineage", {}))
    lineage.update({k: over.pop(k) for k in ("family", "version", "parent") if k in over})
    cfg = {
        "version": 1,
        "train": {
            "trainer": "trainers_for_tests:Counter",
            "max_steps": over.pop("max_steps", 20),
            "per_device_batch_size": over.pop("batch", 1),
            "grad_accum": over.pop("grad_accum", 1),
            "num_devices": over.pop("devices", 1),
            "learning_rate": over.pop("lr", 2e-4),
            "checkpoint_every": 5,
            "eval_every": over.pop("eval_every", 5),
            "output_dir": over.pop("output_dir", "runs/a"),
        },
        "data": {"train": over.pop("data", "train.jsonl")},
        "run": {"max_restarts": 0, "dashboard_every_s": 999, "backoff_s": 0},
        "requirements": {"min_free_disk_gb": 0.0},
        "economics": {"gpu_hourly_usd": 2.0},
        "params": {"batches_per_epoch": 10},
        "lineage": lineage,
    }
    cfg.update(over)
    p = root / "mdt.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def make_data(root: Path, name: str, rows: int) -> str:
    (root / name).write_text(
        "\n".join(json.dumps({"text": f"row {i}", "label": i % 2}) for i in range(rows)) + "\n",
        encoding="utf-8",
    )
    return name


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR))
    shutil.copy(TESTS_DIR / "trainers_for_tests.py", tmp_path / "trainers_for_tests.py")
    return tmp_path


def train(root: Path, **over):
    return run_training(load_config(write_config(root, **over)),
                        with_gate=True, on_line=lambda _: None)


# ---------------------------------------------------------------- the record
def test_a_run_records_the_data_it_trained_on(workspace):
    make_data(workspace, "train.jsonl", 300)
    result = train(workspace)
    snap = result.receipt["dataset_snapshot"]

    assert snap["id"].startswith("ds_")
    assert snap["rows"] == 300, "the count the checks measured, not one invented here"
    assert snap["sha256"] and snap["bytes"] > 0
    assert snap["path"].endswith("train.jsonl")


def test_lineage_is_declared_and_an_undeclared_run_is_a_root(workspace):
    """mdt can see two runs share a checkpoint directory. It cannot see intent."""
    make_data(workspace, "train.jsonl", 50)

    train(workspace)
    rootish = registry.scan(workspace)[0]
    assert rootish.parent is None and rootish.family is None

    train(workspace, family="brainrot", version="v2", parent=rootish.receipt_id,
          output_dir="runs/b")
    child = [m for m in registry.scan(workspace) if m.version == "v2"][0]
    assert child.parent == rootish.receipt_id
    assert child.family == "brainrot"


def test_ancestry_walks_back_and_survives_a_broken_chain(workspace):
    make_data(workspace, "train.jsonl", 50)
    a = train(workspace, family="f", version="v1", output_dir="runs/a")
    b = train(workspace, family="f", version="v2", output_dir="runs/b",
              parent=a.receipt["receipt_id"])
    c = train(workspace, family="f", version="v3", output_dir="runs/c",
              parent=b.receipt["receipt_id"])

    models = registry.scan(workspace)
    chain = registry.ancestry(models, c.receipt["receipt_id"])
    assert [m.version for m in chain] == ["v1", "v2", "v3"], "oldest first"

    assert [m.version for m in registry.children(models, a.receipt["receipt_id"])] == ["v2"]

    # a parent that is not in this workspace stops the walk instead of hanging
    stray = train(workspace, family="f", version="v9", output_dir="runs/d",
                  parent="receipt-from-another-machine")
    models = registry.scan(workspace)
    assert [m.version for m in registry.ancestry(models, stray.receipt["receipt_id"])] == ["v9"]


def test_families_group_by_declared_name_then_by_what_was_trained(workspace):
    make_data(workspace, "train.jsonl", 50)
    train(workspace, family="brainrot", version="v1", output_dir="runs/a")
    train(workspace, family="brainrot", version="v2", output_dir="runs/b")
    train(workspace, output_dir="runs/c")

    groups = registry.families(registry.scan(workspace))
    assert len(groups["brainrot"]) == 2
    assert groups["brainrot"][0].version == "v2", "newest first inside a family"
    assert "trainers_for_tests:Counter" in groups, "undeclared runs group by what they trained"


# ---------------------------------------------------------------- the diff
def test_the_diff_reports_the_data_change_in_rows(workspace):
    """"+2,184 examples" is the sentence. "the hash moved" is not."""
    make_data(workspace, "small.jsonl", 100)
    make_data(workspace, "big.jsonl", 340)
    train(workspace, data="small.jsonl", version="v1", output_dir="runs/a")
    train(workspace, data="big.jsonl", version="v2", output_dir="runs/b")

    models = registry.scan(workspace)
    d = registry.diff(_by_version(models, "v1"), _by_version(models, "v2"))

    assert d["data"]["changed"] is True
    assert d["data"]["rows"] == {"from": 100, "to": 340}
    assert d["data"]["rows_delta"] == 240
    assert d["data"]["id"]["from"] != d["data"]["id"]["to"]


def test_the_diff_names_the_settings_that_moved_and_leaves_the_rest_alone(workspace):
    make_data(workspace, "train.jsonl", 50)
    train(workspace, lr=2e-4, batch=4, version="v1", output_dir="runs/a")
    train(workspace, lr=8e-5, batch=4, grad_accum=3, version="v2", output_dir="runs/b")

    models = registry.scan(workspace)
    d = registry.diff(_by_version(models, "v1"), _by_version(models, "v2"))

    assert d["config"]["train.learning_rate"] == {"from": 2e-4, "to": 8e-5}
    assert d["config"]["train.grad_accum"] == {"from": 1, "to": 3}
    assert "train.per_device_batch_size" not in d["config"], "unchanged settings stay quiet"
    assert d["effective_batch"] == {"from": 4, "to": 12}, "the number that actually trains"

    keys = list(d["config"])
    assert keys.index("train.learning_rate") < keys.index("train.grad_accum"), (
        "the settings a person looks at first come first"
    )


def test_the_diff_reports_which_way_every_metric_moved(workspace):
    make_data(workspace, "train.jsonl", 50)
    train(workspace, max_steps=10, version="v1", output_dir="runs/a")
    train(workspace, max_steps=20, version="v2", output_dir="runs/b")

    models = registry.scan(workspace)
    d = registry.diff(_by_version(models, "v1"), _by_version(models, "v2"))

    assert d["steps"] == {"from": 10, "to": 20}
    assert "value" in d["metrics"], f"the trainer's own metric should be compared: {d['metrics']}"
    row = d["metrics"]["value"]
    assert set(row) == {"from", "to", "delta"}
    assert row["delta"] == pytest.approx(row["to"] - row["from"])


def test_the_diff_claims_nothing_about_cause(workspace):
    """The one rule this feature could break and be worth less than nothing.

    A diff that says "the regression is probably from the new rows" is stating
    a hypothesis in the same type as a measurement, and a reader can no longer
    tell which is which.
    """
    make_data(workspace, "a.jsonl", 40)
    make_data(workspace, "b.jsonl", 90)
    train(workspace, data="a.jsonl", version="v1", output_dir="runs/a")
    train(workspace, data="b.jsonl", version="v2", output_dir="runs/b")

    models = registry.scan(workspace)
    d = registry.diff(_by_version(models, "v1"), _by_version(models, "v2"))

    text = json.dumps(d).lower()
    for word in ("likely", "probably", "because", "caused", "due to", "regression source"):
        assert word not in text, f"the diff speculates: {word}"


# ------------------------------------------------- the Moondream acceptance test
def test_it_answers_the_questions_the_moondream_report_answered_by_hand(workspace):
    """Section 5.5 of engine/TRAINING.md, off the receipts alone.

    r1 to r3 differed in their datasets and step counts, and every lesson in
    that report is "this changed, and that number moved". A person produced it
    by reading six result files. This is the same shape at test scale.
    """
    make_data(workspace, "r1.jsonl", 300)
    make_data(workspace, "r2.jsonl", 420)
    make_data(workspace, "r3.jsonl", 900)

    r1 = train(workspace, data="r1.jsonl", max_steps=10, family="card", version="r1",
               output_dir="runs/r1")
    r2 = train(workspace, data="r2.jsonl", max_steps=20, family="card", version="r2",
               output_dir="runs/r2", parent=r1.receipt["receipt_id"])
    train(workspace, data="r3.jsonl", max_steps=20, lr=1e-4, family="card", version="r3",
          output_dir="runs/r3", parent=r2.receipt["receipt_id"])

    models = registry.scan(workspace)

    # "brainrot v3 descends from v2 descends from v1", without anyone remembering
    chain = registry.ancestry(models, _by_version(models, "r3").receipt_id)
    assert [m.version for m in chain] == ["r1", "r2", "r3"]

    # "species need about ten examples each": the data grew, and a number moved
    d12 = registry.diff(_by_version(models, "r1"), _by_version(models, "r2"))
    assert d12["data"]["rows_delta"] == 120
    assert d12["steps"] == {"from": 10, "to": 20}
    assert d12["metrics"]["value"]["delta"] != 0

    # "run 3 changed the set and the rate": both are named, separately
    d23 = registry.diff(_by_version(models, "r2"), _by_version(models, "r3"))
    assert d23["data"]["rows_delta"] == 480
    assert d23["config"]["train.learning_rate"] == {"from": 2e-4, "to": 1e-4}
    assert d23["steps"] == {"from": 20, "to": 20}, "steps held while the data moved"

    # and the whole family is one thing with three versions in it
    assert [m.version for m in registry.families(models)["card"]] == ["r3", "r2", "r1"]


def _by_version(models: list[registry.Model], version: str) -> registry.Model:
    for m in models:
        if m.version == version:
            return m
    raise AssertionError(f"no run tagged {version}: {[m.version for m in models]}")


# ---------------------------------------------------------------- the pages
def test_the_diff_page_shows_both_sides_and_names_no_cause(workspace):
    make_data(workspace, "a.jsonl", 60)
    make_data(workspace, "b.jsonl", 200)
    a = train(workspace, data="a.jsonl", family="card", version="r1",
              lr=2e-4, output_dir="runs/a")
    b = train(workspace, data="b.jsonl", family="card", version="r2", lr=5e-5,
              output_dir="runs/b", parent=a.receipt["receipt_id"])

    page = ui.page_diff(ui.Session(work_dir=workspace),
                        a.receipt["receipt_id"], b.receipt["receipt_id"])

    assert "r1 &rarr; r2" in page
    assert "+140 rows" in page, "the data change in the units a person thinks in"
    assert "0.0002" in page and "5e-05" in page, "both learning rates, side by side"
    assert "A difference is not a cause" in page
    for word in ("likely", "probably", "caused by"):
        assert word not in page.lower(), f"the page speculates: {word}"


def test_a_run_page_shows_its_family_and_what_to_compare_against(workspace):
    make_data(workspace, "train.jsonl", 50)
    a = train(workspace, family="card", version="r1", output_dir="runs/a")
    b = train(workspace, family="card", version="r2", output_dir="runs/b",
              parent=a.receipt["receipt_id"])

    page = ui.page_model(ui.Session(work_dir=workspace), b.receipt["receipt_id"])

    assert "Where it came from" in page
    assert "lin-node here" in page, "this run is marked in its own chain"
    assert f'href="/models/{a.receipt["receipt_id"]}"' in page, "its parent is a link"
    assert f'/vs/{a.receipt["receipt_id"]}"' in page, "and is offered for comparison"


def test_a_lone_run_says_how_to_join_it_up(workspace):
    make_data(workspace, "train.jsonl", 50)
    r = train(workspace, output_dir="runs/a")
    page = ui.page_model(ui.Session(work_dir=workspace), r.receipt["receipt_id"])

    assert "only run" in page
    assert "lineage.parent" in page, "it says what would connect them"


def test_the_models_page_groups_a_family_together(workspace):
    make_data(workspace, "train.jsonl", 50)
    train(workspace, family="card", version="r1", output_dir="runs/a")
    train(workspace, family="card", version="r2", output_dir="runs/b")

    page = ui.page_models(ui.Session(work_dir=workspace))
    assert 'class="family"' in page
    assert "card" in page and "2 run(s)" in page
    assert page.index("r2") < page.index("r1"), "newest first inside the family"


def test_a_diff_against_a_receipt_that_is_not_here_is_an_answer(workspace):
    make_data(workspace, "train.jsonl", 50)
    r = train(workspace, output_dir="runs/a")
    page = ui.page_diff(ui.Session(work_dir=workspace), r.receipt["receipt_id"], "nope")

    assert "Not found" in page and "nope" in page
    assert "Traceback" not in page


def test_a_run_says_what_it_was_for(workspace):
    """The agent sets the job up, so it is the one that knows why."""
    make_data(workspace, "train.jsonl", 40)
    r = train(workspace, output_dir="runs/a",
              lineage={"purpose": "probe", "note": "checking the batch size fits"})

    lineage = r.receipt["lineage"]
    assert lineage["purpose"] == "probe"
    assert lineage["note"] == "checking the batch size fits"

    m = registry.scan(workspace)[0]
    assert m.purpose == "probe" and m.note == "checking the batch size fits"

    page = ui.page_models(ui.Session(work_dir=workspace))
    assert "probe" in page and "checking the batch size fits" in page


def test_a_rerun_that_trains_nothing_is_not_shown_as_one_that_did(workspace):
    """The failure this whole tool exists to prevent, found in its own app.

    A re-run whose checkpoint is already at the target launches no trainer and
    produces no weights. It reported 400 / 400 with a PASS verdict, in a table
    next to the run that did the work, and the only difference was an em dash
    in the loss column.
    """
    make_data(workspace, "train.jsonl", 40)
    first = train(workspace, max_steps=10, output_dir="runs/a")
    again = train(workspace, max_steps=10, output_dir="runs/a")

    assert first.attempts and not again.attempts, "the second one launched nothing"

    models = {m.receipt_id: m for m in registry.scan(workspace)}
    did = models[first.receipt["receipt_id"]]
    did_not = models[again.receipt["receipt_id"]]

    assert did.trained is True
    assert did_not.trained is False
    assert did_not.steps == did.steps, "and it still claims the same step count"

    page = ui.page_models(ui.Session(work_dir=workspace))
    assert page.count("trained nothing") >= 1, "so the table has to say which is which"
