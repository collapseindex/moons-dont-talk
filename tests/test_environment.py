"""Where a run happens, and the two numbers that depend on knowing.

`train.num_devices` multiplies the projected cost and the effective batch size.
It had no field in Setup and Save reset it to 1 every time, so a job on eight
rented GPUs was priced and batched as one. These tests are about that, and about
the gate refusing to describe another machine's disk as though it were checked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moons_dont_talk import ui
from moons_dont_talk.checks.env import check_device_count, check_target
from moons_dont_talk.config import ConfigError, load_config


def write(root: Path, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "trainer": "t:T",
            "max_steps": 400,
            "per_device_batch_size": 8,
            "grad_accum": 4,
            "num_devices": over.pop("devices", 1),
            "max_seq_len": 2048,
            "output_dir": "runs/exp1",
        },
        "run": {"max_restarts": 5, "stall_factor": 12, "seed": 7},
        "requirements": {"min_free_disk_gb": 200, "max_hours": 4},
        "economics": {"gpu_hourly_usd": 3.29},
        "data": {"train": "data/train.jsonl", "val": "data/val.jsonl"},
        "environment": {"target": over.pop("target", "local"),
                        "device": over.pop("device", "")},
        "params": {"rank": 16},
    }
    cfg.update(over)
    p = root / "mdt.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


FORM = {
    "trainer": "t:T", "max_steps": 400, "batch": 8, "grad_accum": 4,
    "checkpoint_every": 50, "learning_rate": "2e-4", "output_dir": "runs/exp1",
    "seed": 7, "max_hours": 4, "gpu_hourly_usd": 3.29, "params": "{\"rank\": 16}",
}


# ---------------------------------------------------------------- the merge
def test_saving_setup_keeps_the_keys_the_form_does_not_own(tmp_path):
    """Setup shows a subset of the config. It used to write only that subset.

    Opening the page and pressing Save with nothing edited rebuilt the file from
    the form's fields, so everything else went: sequence length, restart policy,
    stall thresholds, the disk floor, the eval split.
    """
    existing = json.loads(write(tmp_path, devices=8).read_text(encoding="utf-8"))
    body = dict(FORM, devices=8, target="local", device_name="")

    after = ui.build_config(body, tmp_path, existing)

    assert after["train"]["max_seq_len"] == 2048
    assert after["run"]["max_restarts"] == 5, "the form has no restart field and must not guess"
    assert after["run"]["stall_factor"] == 12
    assert after["requirements"]["min_free_disk_gb"] == 200
    assert after["data"]["val"] == "data/val.jsonl"


def test_the_device_count_survives_a_save(tmp_path):
    """The number that is wrong twice: cost and effective batch both scale by it."""
    existing = json.loads(write(tmp_path, devices=8).read_text(encoding="utf-8"))
    after = ui.build_config(dict(FORM, devices=8, target="modal"), tmp_path, existing)

    assert after["train"]["num_devices"] == 8
    assert after["environment"]["target"] == "modal"

    hours, rate = 4, 3.29
    assert hours * rate * after["train"]["num_devices"] == pytest.approx(105.28)
    assert 8 * 4 * after["train"]["num_devices"] == 256


def test_a_new_config_still_gets_sensible_defaults(tmp_path):
    """Merging must not mean a first save writes a config with holes in it."""
    cfg = ui.build_config(dict(FORM, devices=1, target="local"), tmp_path, {})

    assert cfg["version"] == 1
    assert cfg["run"]["max_restarts"] == 3
    assert cfg["requirements"]["min_free_disk_gb"] == 5
    assert cfg["environment"]["target"] == "local"
    assert cfg["train"]["num_devices"] == 1


def test_clearing_a_budget_field_clears_it_in_the_file(tmp_path):
    """A merge must not make a limit impossible to remove."""
    existing = json.loads(write(tmp_path).read_text(encoding="utf-8"))
    after = ui.build_config(dict(FORM, max_hours="", devices=1, target="local"),
                            tmp_path, existing)

    assert "max_hours" not in after["requirements"]
    assert "max_cost_usd" not in after["requirements"], "the form sent neither, so neither stays"
    assert after["requirements"]["min_free_disk_gb"] == 200, "but a key the form cannot see does"


def test_an_unknown_target_is_not_written_through(tmp_path):
    """The form is a select, so anything else arrived from somewhere else."""
    cfg = ui.build_config(dict(FORM, devices=1, target="; rm -rf /"), tmp_path, {})
    assert cfg["environment"]["target"] == "local"


# ---------------------------------------------------------------- the config
def test_the_target_has_to_be_one_mdt_knows(tmp_path):
    with pytest.raises(ConfigError, match="environment.target"):
        load_config(write(tmp_path, target="aws-maybe"))


def test_a_device_count_below_one_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="num_devices"):
        load_config(write(tmp_path, devices=0))


# ---------------------------------------------------------------- the checks
def test_a_remote_target_is_unavailable_not_pass(tmp_path):
    """The machine checks measured a machine. Saying which one is the whole job.

    PASS here would mean the disk and GPU readings above describe the box that
    will train, and on rented compute they describe a laptop.
    """
    local = check_target(load_config(write(tmp_path, target="local")))
    assert local.status == "PASS"

    remote = check_target(load_config(write(tmp_path, target="modal", device="A100-40GB")))
    assert remote.status == "UNAVAILABLE"
    assert "modal" in remote.detail and "A100-40GB" in remote.detail
    assert remote.evidence["target"] == "modal"


def test_declaring_more_devices_than_exist_fails_a_local_run(tmp_path, monkeypatch):
    monkeypatch.setattr("moons_dont_talk.checks.env.detect_gpus", lambda: (2, "test"))
    f = check_device_count(load_config(write(tmp_path, devices=8, target="local")))

    assert f.status == "FAIL"
    assert "4x" in f.detail, f"the size of the error belongs in the message: {f.detail}"
    assert f.evidence == {"declared": 8, "visible": 2, "probe": "test", "target": "local"}


def test_a_matching_device_count_passes(tmp_path, monkeypatch):
    monkeypatch.setattr("moons_dont_talk.checks.env.detect_gpus", lambda: (8, "test"))
    f = check_device_count(load_config(write(tmp_path, devices=8)))
    assert f.status == "PASS"


def test_the_same_mismatch_is_unavailable_when_this_is_not_the_target(tmp_path, monkeypatch):
    """Not a pass and not a failure: this machine is not the one being described."""
    monkeypatch.setattr("moons_dont_talk.checks.env.detect_gpus", lambda: (2, "test"))
    f = check_device_count(load_config(write(tmp_path, devices=8, target="runpod")))

    assert f.status == "UNAVAILABLE"
    assert "not the target" in f.detail
    assert "8" in f.detail, "the declared number is what the cost projection used"


@pytest.mark.parametrize("target,expected", [("local", "NA"), ("modal", "UNAVAILABLE")])
def test_one_device_and_no_gpu_reads_differently_by_target(tmp_path, monkeypatch, target, expected):
    """On this machine a CPU job is a normal thing. On a rented box it is a blank."""
    monkeypatch.setattr("moons_dont_talk.checks.env.detect_gpus", lambda: (0, "test"))
    f = check_device_count(load_config(write(tmp_path, devices=1, target=target)))
    assert f.status == expected


def test_no_probe_means_unavailable_not_pass(tmp_path, monkeypatch):
    monkeypatch.setattr("moons_dont_talk.checks.env.detect_gpus", lambda: (None, "none"))
    f = check_device_count(load_config(write(tmp_path, devices=4)))
    assert f.status == "UNAVAILABLE"
    assert "not checked" in f.detail


# ---------------------------------------------------------------- the page
def test_the_environment_survives_a_round_trip_through_the_config(tmp_path):
    """Setup was a page once. The fields it wrote are still the fields that run.

    The form went with the wizard: an agent writes mdt.yaml now. What has to
    keep working is that these values reach the config and come back out.
    """
    cfg = ui.build_config(dict(FORM, devices=8, target="modal",
                               device_name="A100-40GB"), tmp_path, {})
    (tmp_path / "mdt.json").write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_config(tmp_path / "mdt.json")

    assert loaded.train.num_devices == 8
    assert loaded.environment.target == "modal"
    assert loaded.environment.device == "A100-40GB"
