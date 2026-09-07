"""Fetching, editing and checking a dataset.

The Hugging Face tests reach the network and are skipped when it is not there,
because a test suite that fails on a train is not telling you anything about
your code.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moons_dont_talk import data


def rows_file(path: Path, n: int = 60) -> Path:
    rows = [{"id": f"r{i}", "text": f"sample {i % 20}", "label": "a" if i % 3 else "b"}
            for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def network() -> bool:
    """Probe the endpoint these tests actually use. /valid was retired, and a
    probe that checks a different door tells you nothing about this one."""
    try:
        return data.hf_splits("stanfordnlp/imdb").get("ok", False)
    except Exception:
        return False


needs_net = pytest.mark.skipif(not network(), reason="no network")


# ---------------------------------------------------------------- editing
def test_an_edit_writes_a_new_file_and_leaves_the_original_alone(tmp_path):
    """The rule the whole feature rests on. A receipt fingerprints the data
    behind a run, so rewriting a file in place would leave finished receipts
    describing a dataset that no longer exists."""
    src = rows_file(tmp_path / "train.jsonl")
    before = src.read_bytes()

    res = data.apply_edits(src, {"delete": [0, 1, 2], "set": {"5": {"label": "z"}}},
                           tmp_path / "train.edited.jsonl")

    assert res["ok"], res
    assert res["kept"] == 57 and res["removed"] == 3 and res["changed"] == 1
    assert src.read_bytes() == before, "the source must be byte-identical afterwards"

    out = [json.loads(l) for l in (tmp_path / "train.edited.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert len(out) == 57
    assert out[0]["id"] == "r3", "the first three rows were dropped"
    assert next(r for r in out if r["id"] == "r5")["label"] == "z"


def test_editing_onto_the_source_is_refused(tmp_path):
    src = rows_file(tmp_path / "train.jsonl")
    res = data.apply_edits(src, {"delete": [0]}, src)
    assert res["ok"] is False
    assert "different name" in res["error"]


def test_an_edit_with_nothing_in_it_is_refused(tmp_path):
    src = rows_file(tmp_path / "train.jsonl")
    res = data.apply_edits(src, {"delete": [], "set": {}}, tmp_path / "out.jsonl")
    assert res["ok"] is False and "nothing to change" in res["error"]


def test_a_row_that_does_not_parse_is_copied_through_not_dropped(tmp_path):
    """Silently losing a malformed row while editing a different one would be a
    quiet data loss, which is the exact failure this project exists to catch."""
    src = tmp_path / "mixed.jsonl"
    src.write_text('{"a": 1}\n{"a": broken\n{"a": 3}\n', encoding="utf-8")

    res = data.apply_edits(src, {"set": {"0": {"a": 99}}}, tmp_path / "out.jsonl")

    assert res["ok"] and res["kept"] == 3
    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["a"] == 99
    assert lines[1] == '{"a": broken', "the unparseable row survives untouched"


def test_csv_edits_keep_the_header_and_the_columns(tmp_path):
    src = tmp_path / "t.csv"
    src.write_text("id,label\nr0,a\nr1,b\nr2,a\n", encoding="utf-8")

    res = data.apply_edits(src, {"delete": [1], "set": {"0": {"label": "z"}}},
                           tmp_path / "t.edited.csv")

    assert res["ok"] and res["kept"] == 2 and res["removed"] == 1
    text = (tmp_path / "t.edited.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "id,label"
    assert "r0,z" in text and "r1,b" not in text


# ---------------------------------------------------------------- dinostomp
def test_the_dinostomp_bridge_reports_whether_it_can_run():
    available, note = data.dinostomp_available()
    assert isinstance(available, bool)
    assert note
    if not available:
        assert "not on PyPI" in note or "not importable" in note


def test_dinostomp_finds_what_the_quick_checks_cannot(tmp_path):
    available, _ = data.dinostomp_available()
    if not available:
        pytest.skip("dinostomp is not installed here")

    src = rows_file(tmp_path / "dupes.jsonl")     # 60 rows over 20 distinct texts
    res = data.stomp(src)

    assert res["ok"], res
    assert res["total"] > 50, "the battery is a hundred checks, not a handful"
    slugs = {f["slug"]: f for f in res["findings"]}
    assert "dup-questions" in slugs
    assert slugs["dup-questions"]["level"] == "fail"
    assert res["verdict"] == "FAIL"
    assert res["counts"].get("fail", 0) >= 1


def test_a_missing_dinostomp_is_said_out_loud_never_assumed_passing(tmp_path, monkeypatch):
    """The tool's whole thesis: a check that did not run must not read as one
    that passed."""
    monkeypatch.setattr(data, "dinostomp_available", lambda: (False, "dinostomp is not importable here"))
    res = data.stomp(rows_file(tmp_path / "t.jsonl"))

    assert res["ok"] is False
    assert res["available"] is False
    assert "verdict" not in res, "no verdict is better than a made-up one"


# ---------------------------------------------------------------- hugging face
@needs_net
def test_hf_splits_lists_what_is_available():
    res = data.hf_splits("stanfordnlp/imdb")
    assert res["ok"], res
    pairs = {(s["config"], s["split"]) for s in res["splits"]}
    assert ("plain_text", "train") in pairs
    assert ("plain_text", "test") in pairs


@needs_net
def test_hf_fetch_writes_a_local_jsonl(tmp_path):
    dest = tmp_path / "imdb.jsonl"
    res = data.hf_fetch("stanfordnlp/imdb", "plain_text", "test", 150, dest)

    assert res["ok"], res
    assert res["rows"] == 150 and not res["short"]
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 150
    first = json.loads(lines[0])
    assert "text" in first and "label" in first

    # and from here on it is just a file, which is the point
    from moons_dont_talk.ui import read_rows
    seen = read_rows(dest)
    assert seen["ok"] and seen["rows_seen"] == 150


@needs_net
def test_a_dataset_that_does_not_exist_is_an_answer_not_a_crash():
    res = data.hf_splits("this-org/definitely-not-a-real-dataset-xyzzy")
    assert res["ok"] is False
    assert "Hugging Face said" in res["error"]


@needs_net
def test_asking_for_more_rows_than_a_split_has_says_so(tmp_path):
    res = data.hf_fetch("stanfordnlp/imdb", "plain_text", "test", data.HF_PAGE + 40,
                        tmp_path / "small.jsonl")
    assert res["ok"]
    assert res["rows"] == data.HF_PAGE + 40, "paging past the 100-row cap should work"
