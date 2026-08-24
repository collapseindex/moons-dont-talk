"""Receipt tests: drift invalidates, tampering is caught, untouched is valid."""

from __future__ import annotations

import json

import yaml

from corpus import CASES, build_case
from moons_dont_talk.config import load_config
from moons_dont_talk.gate import run_gate
from moons_dont_talk.receipt import INVALID, TAMPERED, VALID, verify_receipt

CLEAN = next(c for c in CASES if c.name == "clean_control")


def _gate(tmp_path):
    cfg_path = build_case(tmp_path, CLEAN)
    result = run_gate(load_config(cfg_path), with_canary=False, write=True)
    assert result.receipt_path is not None
    return cfg_path, result.receipt_path


def test_untouched_receipt_is_valid(tmp_path):
    _, receipt = _gate(tmp_path)
    res = verify_receipt(receipt)
    assert res.status == VALID, res.reasons


def test_config_drift_invalidates_with_field_diff(tmp_path):
    cfg_path, receipt = _gate(tmp_path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["train"]["grad_accum"] = 16
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    res = verify_receipt(receipt)
    assert res.status == INVALID
    assert any("train.grad_accum: 1 -> 16" in r for r in res.reasons), res.reasons


def test_data_drift_invalidates(tmp_path):
    cfg_path, receipt = _gate(tmp_path)
    with (tmp_path / "data" / "train.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "one more row after the gate", "label": 0}) + "\n")
    res = verify_receipt(receipt)
    assert res.status == INVALID
    assert any("data changed" in r for r in res.reasons), res.reasons


def test_edited_receipt_is_tampered(tmp_path):
    _, receipt = _gate(tmp_path)
    body = json.loads(receipt.read_text(encoding="utf-8"))
    body["verdict"] = "PASS"
    body["checks"] = []
    receipt.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    res = verify_receipt(receipt)
    assert res.status == TAMPERED
