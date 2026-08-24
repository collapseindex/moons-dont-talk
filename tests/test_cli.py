"""CLI smoke: the commands run end to end and exit with the documented codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from corpus import CASES, build_case

SRC = str(Path(__file__).resolve().parents[1] / "src")
CLEAN = next(c for c in CASES if c.name == "clean_control")
NAN = next(c for c in CASES if c.name == "nan_loss")


def _mdt(*args, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", "moons_dont_talk.cli", *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=300)


def test_init_plan_gate_verify_roundtrip(tmp_path):
    build_case(tmp_path, CLEAN)
    res = _mdt("plan", cwd=tmp_path)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "[plan]" in res.stdout

    res = _mdt("gate", "--json", cwd=tmp_path)
    assert res.returncode == 0, res.stderr + res.stdout
    payload = json.loads(res.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["receipt_id"].startswith("mdt_")

    res = _mdt("verify", payload["receipt_path"], cwd=tmp_path)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "VALID" in res.stdout


def test_failing_gate_exits_one(tmp_path):
    build_case(tmp_path, NAN)
    res = _mdt("gate", cwd=tmp_path)
    assert res.returncode == 1, res.stderr + res.stdout
    assert "do not launch" in res.stdout


def test_init_writes_template(tmp_path):
    res = _mdt("init", cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "mdt.yaml").exists()
    res = _mdt("init", cwd=tmp_path)
    assert res.returncode == 2
