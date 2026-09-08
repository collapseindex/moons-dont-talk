"""The first optional Trainer capability: does this batch size actually fit.

Every one of these drives a real subprocess through `probe_entry`, because the
thing being tested is that an out-of-memory error in another process is
distinguishable from a bug in another process, and that only means anything if
another process is involved. See docs/RESPEC.md, step 4.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from moons_dont_talk.adapters.probe_entry import (
    RESULT_ERROR,
    RESULT_OK,
    RESULT_OOM,
    RESULT_UNSUPPORTED,
    looks_like_oom,
)
from moons_dont_talk.checks.memory import (
    Probe,
    check_micro_batch,
    run_memory_checks,
    run_probe,
    search_micro_batch,
)
from moons_dont_talk.config import load_config

TESTS_DIR = Path(__file__).resolve().parent


def write_config(root: Path, **over) -> Path:
    cfg = {
        "version": 1,
        "train": {
            "trainer": over.pop("trainer", "trainers_for_tests:Fits"),
            "max_steps": 10,
            "per_device_batch_size": over.pop("batch", 8),
            "output_dir": "runs/t",
        },
        "params": {"batches_per_epoch": 10},
        "run": {"max_restarts": 0},
        "requirements": {"min_free_disk_gb": 0.0},
        "probe": over.pop("probe", {}),
    }
    if over.pop("train_extra", False):
        # what the canary needs to complete: a checkpoint cadence and enough steps
        cfg["train"].update({"max_steps": 40, "checkpoint_every": 5, "eval_every": 10})
    params = over.pop("params", None)
    if params is not None:
        cfg["params"] = params
    cfg.update(over)
    p = root / "mdt.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR))
    shutil.copy(TESTS_DIR / "trainers_for_tests.py", tmp_path / "trainers_for_tests.py")
    return tmp_path


def cfg_for(root: Path, **over):
    return load_config(write_config(root, **over))


# ---------------------------------------------------------------- the classifier
def test_an_out_of_memory_error_is_told_apart_from_a_bug():
    """The distinction the whole probe rests on."""
    for exc in (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
                RuntimeError("HIP out of memory"),
                MemoryError("cannot allocate memory"),
                RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate")):
        assert looks_like_oom(exc), exc

    for exc in (KeyError("input_ids"), ValueError("expected 3 dims, got 2"),
                FileNotFoundError("no such file: data/train.jsonl"),
                RuntimeError("shape mismatch")):
        assert not looks_like_oom(exc), exc


def test_a_named_out_of_memory_type_counts_even_with_an_odd_message():
    class OutOfMemoryError(RuntimeError):
        pass

    assert looks_like_oom(OutOfMemoryError("device 0 has nothing left"))


# ---------------------------------------------------------------- one probe
def test_a_probe_that_fits_reports_what_it_cost(workspace):
    cfg = cfg_for(workspace, batch=4, params={"device_mb": 24000, "mb_per_example": 2000})
    p = run_probe(cfg, 4, workspace / "probes")

    assert p.result == RESULT_OK
    assert p.mem_peak_mb == 9000 and p.mem_total_mb == 24000
    assert p.headroom_pct == pytest.approx(62.5)


def test_a_probe_that_does_not_fit_says_so_without_a_traceback(workspace):
    cfg = cfg_for(workspace, params={"device_mb": 8000, "mb_per_example": 2000})
    p = run_probe(cfg, 8, workspace / "probes")

    assert p.result == RESULT_OOM
    assert "out of memory" in p.detail.lower()
    assert p.headroom_pct is None, "a size that did not fit has no margin to report"


def test_a_broken_probe_is_an_error_not_a_size_that_does_not_fit(workspace):
    """The failure mode that would silently shrink somebody's batch size."""
    cfg = cfg_for(workspace, trainer="trainers_for_tests:ProbeBroken")
    p = run_probe(cfg, 8, workspace / "probes")

    assert p.result == RESULT_ERROR
    assert p.result != RESULT_OOM
    assert "KeyError" in p.detail


def test_a_trainer_without_the_capability_says_so(workspace):
    cfg = cfg_for(workspace, trainer="trainers_for_tests:Counter")
    p = run_probe(cfg, 8, workspace / "probes")

    assert p.result == RESULT_UNSUPPORTED
    assert "probe_step" in p.detail


# ---------------------------------------------------------------- the search
def test_the_configured_size_fitting_costs_exactly_one_probe(workspace):
    """The common answer is "yes, and here is the margin". It should be cheap."""
    cfg = cfg_for(workspace, batch=4, params={"device_mb": 24000, "mb_per_example": 2000})
    search = search_micro_batch(cfg, workspace / "probes")

    assert search.largest_fitting == 4
    assert len(search.probes) == 1


def test_the_search_finds_the_largest_size_that_fits(workspace):
    """8 does not fit in 12 GB at 2 GB an example; 5 does, with room."""
    cfg = cfg_for(workspace, batch=8,
                  params={"device_mb": 12000, "mb_per_example": 2000, "mb_overhead": 0})
    search = search_micro_batch(cfg, workspace / "probes")

    assert search.largest_fitting == 5, [p.to_dict() for p in search.probes]
    assert len(search.probes) <= cfg.probe.max_probes

    # Fitting and being big enough to choose are different things. 6 x 2000
    # lands on exactly 12000: it ran, and it left nothing, so the search kept
    # going down. Choosing it would be choosing to OOM on the first batch that
    # is longer than the probed one.
    by_size = {p.micro_batch: p for p in search.probes}
    assert by_size[6].fits and by_size[6].headroom_pct == 0.0
    assert by_size[5].headroom_pct >= cfg.probe.min_headroom_pct
    assert search.largest_fitting != 6


def test_the_search_respects_its_probe_budget(workspace):
    """Every probe is a real process building a real model."""
    cfg = cfg_for(workspace, batch=64, probe={"max_probes": 3},
                  params={"device_mb": 4000, "mb_per_example": 500, "mb_overhead": 0})
    search = search_micro_batch(cfg, workspace / "probes")

    assert len(search.probes) <= 3


def test_headroom_is_required_not_just_fitting(workspace):
    """A size that fits with nothing to spare fits until the longest batch."""
    tight = cfg_for(workspace, batch=6, probe={"min_headroom_pct": 30.0},
                    params={"device_mb": 12000, "mb_per_example": 2000, "mb_overhead": 0})
    search = search_micro_batch(tight, workspace / "probes")

    at_six = next(p for p in search.probes if p.micro_batch == 6)
    assert at_six.fits, "6 x 2000 fits in 12000 exactly"
    assert at_six.headroom_pct == 0.0
    assert search.largest_fitting == 4, "but 30% free means 4"


def test_a_broken_probe_stops_the_search_instead_of_bisecting_down(workspace):
    cfg = cfg_for(workspace, trainer="trainers_for_tests:ProbeBroken", batch=8)
    search = search_micro_batch(cfg, workspace / "probes")

    assert search.error and "KeyError" in search.error
    assert search.largest_fitting is None
    assert len(search.probes) == 1, "there is nothing to learn by trying smaller"


# ---------------------------------------------------------------- the finding
def test_the_finding_passes_when_it_fits_with_room(workspace):
    cfg = cfg_for(workspace, batch=4, params={"device_mb": 24000, "mb_per_example": 2000})
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    assert f.status == "PASS"
    assert f.phase == "memory"
    assert "9,000 MB" in f.detail and "62% free" in f.detail
    assert f.evidence["configured"] == 4


def test_the_finding_fails_when_the_configured_size_does_not_fit(workspace):
    cfg = cfg_for(workspace, batch=8,
                  params={"device_mb": 12000, "mb_per_example": 2000, "mb_overhead": 0})
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    assert f.status == "FAIL"
    assert "ran out of memory" in f.detail
    assert "5 is the largest" in f.detail, "and it says what would work"


def test_a_thin_margin_warns_rather_than_passing(workspace):
    cfg = cfg_for(workspace, batch=6, probe={"min_headroom_pct": 30.0},
                  params={"device_mb": 12000, "mb_per_example": 2000, "mb_overhead": 0})
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    assert f.status == "WARN"
    assert "under the 30% floor" in f.detail


def test_no_capability_is_unavailable_and_never_a_pass(workspace):
    """The rule this whole feature had to be built around."""
    cfg = cfg_for(workspace, trainer="trainers_for_tests:Counter")
    findings, search = run_memory_checks(cfg, workspace / "probes")

    assert len(findings) == 1
    assert findings[0].status == "UNAVAILABLE"
    assert "probe_step" in findings[0].detail
    assert "unknown rather than fine" in findings[0].detail
    assert not search.supported


def test_a_probe_that_reports_nothing_leaves_the_margin_unjudged(workspace):
    """It ran. That is not the same as knowing it had room."""
    cfg = cfg_for(workspace, trainer="trainers_for_tests:ProbeSilent", batch=8)
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    assert f.status == "UNAVAILABLE"
    assert "did not report the device total" in f.detail


def test_a_broken_probe_is_unavailable_not_a_failure(workspace):
    """Reporting FAIL here would blame the batch size for a bug in the trainer."""
    cfg = cfg_for(workspace, trainer="trainers_for_tests:ProbeBroken", batch=8)
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    assert f.status == "UNAVAILABLE"
    assert "not memory" in f.detail


def test_turning_the_probe_off_is_unavailable_not_absent(workspace):
    cfg = cfg_for(workspace, probe={"micro_batch": False})
    findings, _ = run_memory_checks(cfg, workspace / "probes")

    assert findings[0].status == "UNAVAILABLE"
    assert "probe.micro_batch is off" in findings[0].detail


def test_a_command_job_cannot_be_probed_and_says_which_part_is_missing(workspace):
    p = workspace / "mdt.json"
    p.write_text(json.dumps({
        "version": 1,
        "train": {"command": "python train.py", "max_steps": 10,
                  "per_device_batch_size": 8, "output_dir": "runs/t"},
        "requirements": {"min_free_disk_gb": 0.0},
    }), encoding="utf-8")
    findings, _ = run_memory_checks(load_config(p), workspace / "probes")

    assert findings[0].status == "UNAVAILABLE"
    assert "needs a Trainer" in findings[0].detail


def test_the_evidence_carries_every_probe_that_was_run(workspace):
    """A conclusion without its attempts is a number somebody has to trust."""
    cfg = cfg_for(workspace, batch=8,
                  params={"device_mb": 12000, "mb_per_example": 2000, "mb_overhead": 0})
    f = check_micro_batch(cfg, search_micro_batch(cfg, workspace / "probes"))

    tried = f.evidence["probes"]
    assert len(tried) >= 2
    assert {p["micro_batch"] for p in tried} >= {8, 5}
    assert all("result" in p and "wall_s" in p for p in tried)
    assert f.evidence["largest_fitting"] == 5


def test_a_probe_that_dies_without_reporting_is_its_own_answer(workspace):
    """The driver killing the process is common, and it is not a pass."""
    cfg = cfg_for(workspace)
    killed = Probe(8, "killed", "the probe process died without reporting")
    search = search_micro_batch(cfg, workspace / "probes",
                                launch=lambda *_a, **_k: killed)
    f = check_micro_batch(cfg, search)

    assert f.status == "FAIL"
    assert "did not survive" in f.detail


# ---------------------------------------------------------------- the gate
def test_the_quick_pass_never_probes(workspace):
    """It promises to touch no accelerator, and probing is a launch."""
    from moons_dont_talk.gate import run_gate

    result = run_gate(cfg_for(workspace), with_canary=False, write=False)
    ids = [f.check_id for f in result.findings]

    assert "memory-micro-batch" not in ids
    assert not (workspace / "runs" / "t" / "mdt" / "probe").exists()


def test_the_full_gate_probes_and_puts_it_in_the_receipt(workspace):
    from moons_dont_talk.gate import run_gate

    cfg = cfg_for(workspace, batch=4, params={"device_mb": 24000, "mb_per_example": 2000})
    result = run_gate(cfg, with_canary=True, write=False)

    f = next(x for x in result.findings if x.check_id == "memory-micro-batch")
    assert f.status == "PASS"
    assert f.phase == "memory"
    assert result.to_dict()["probe"]["largest_fitting"] == 4


def test_a_gate_on_a_trainer_without_the_capability_is_not_blocked_by_it(workspace):
    """UNAVAILABLE is honest and it is not a failure. It must not stop a run."""
    from moons_dont_talk.gate import run_gate

    cfg = cfg_for(workspace, trainer="trainers_for_tests:Counter", batch=1,
                  train_extra=True)
    result = run_gate(cfg, with_canary=True, write=False)

    f = next(x for x in result.findings if x.check_id == "memory-micro-batch")
    assert f.status == "UNAVAILABLE"
    blocking = [x.check_id for x in result.findings if x.status == "FAIL"]
    assert "memory-micro-batch" not in blocking
    assert not blocking, f"an unmeasured margin blocks nothing, and neither did anything else: {blocking}"


def test_the_full_gate_can_actually_launch_a_trainer(workspace):
    """D-017. The canary read train.command, which a Trainer job does not set.

    So on the one job shape the Trainer API exists for, the canary launched the
    string "None" and every canary and checkpoint check failed for a reason
    that had nothing to do with the job. No test ran this combination, which is
    why it survived: the command-shaped jobs were covered and the Trainer-shaped
    ones went through run_training, which had its own command builder.
    """
    from moons_dont_talk.gate import run_gate

    cfg = cfg_for(workspace, trainer="trainers_for_tests:Counter", batch=1,
                  train_extra=True)
    result = run_gate(cfg, with_canary=True, write=False)

    by_id = {f.check_id: f for f in result.findings}
    assert by_id["canary-exit"].status == "PASS", by_id["canary-exit"].detail
    assert by_id["canary-telemetry"].status == "PASS"
    assert by_id["canary-progress"].status == "PASS"
    assert by_id["checkpoint-write"].status == "PASS"
    assert by_id["checkpoint-restore"].status == "PASS"
    assert by_id["checkpoint-resume"].status == "PASS"
