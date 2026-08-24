"""Negative tests: every check fires on its planted defect, and the clean
control blocks nothing. The scoreboard test at the end prints defect
recall and the false-block rate."""

from __future__ import annotations

import pytest

from corpus import CASES, build_case
from moons_dont_talk.config import load_config
from moons_dont_talk.findings import FAIL, WARN
from moons_dont_talk.gate import run_gate

SCOREBOARD: dict[str, dict] = {}


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_planted_defect(case, tmp_path):
    cfg_path = build_case(tmp_path, case)
    cfg = load_config(cfg_path)
    result = run_gate(cfg, with_canary=case.needs_canary, write=True)
    statuses = {f.check_id: f.status for f in result.findings}

    if case.expect_check is None:
        fails = [f for f in result.findings if f.status == FAIL]
        warns = [f for f in result.findings if f.status == WARN]
        SCOREBOARD[case.name] = {"kind": "control", "false_blocks": len(fails), "false_warns": len(warns)}
        assert not fails, "clean control produced FAIL: " + "; ".join(f"{f.check_id}: {f.detail}" for f in fails)
        assert not warns, "clean control produced WARN: " + "; ".join(f"{f.check_id}: {f.detail}" for f in warns)
        assert result.verdict == "PASS"
        assert result.receipt_path is not None and result.receipt_path.exists()
        return

    observed = statuses.get(case.expect_check)
    SCOREBOARD[case.name] = {"kind": "planted", "expect": (case.expect_check, case.expect_status), "observed": observed}
    detail = next((f.detail for f in result.findings if f.check_id == case.expect_check), "(check not present)")
    assert observed == case.expect_status, f"{case.expect_check}: expected {case.expect_status}, got {observed}: {detail}"


def test_zz_scoreboard(capsys):
    planted = {k: v for k, v in SCOREBOARD.items() if v["kind"] == "planted"}
    controls = {k: v for k, v in SCOREBOARD.items() if v["kind"] == "control"}
    caught = sum(1 for v in planted.values() if v["observed"] == v["expect"][1])
    blocks = sum(v["false_blocks"] for v in controls.values())
    with capsys.disabled():
        print(
            f"\n[moons-dont-talk corpus] defect recall {caught}/{len(planted)}; "
            f"false blocks {blocks}/{len(controls)} clean controls"
        )
    assert planted, "corpus ran no planted cases"
    assert caught == len(planted)
    assert blocks == 0
