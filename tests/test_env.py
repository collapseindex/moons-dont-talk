"""Environment checks that need a faked machine to test."""

from __future__ import annotations

import shutil
from collections import namedtuple

from moons_dont_talk.checks.env import DISK_FREE_PLAUSIBLE_MAX_GB, GB, check_disk_free
from moons_dont_talk.findings import FAIL, PASS, UNAVAILABLE

Usage = namedtuple("usage", "total used free")


def _fake_usage(monkeypatch, free_gb: float):
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(total=free_gb * GB * 2, used=free_gb * GB, free=free_gb * GB))


def test_container_overlay_exabytes_is_unavailable_not_pass(tmp_path, monkeypatch):
    # F-004: Modal's overlay reported 8,589,934,592 GB free and the check said PASS.
    _fake_usage(monkeypatch, 8_589_934_592.0)
    f = check_disk_free(tmp_path, 5.0)
    assert f.status == UNAVAILABLE
    assert "not a real disk" in f.detail


def test_plausible_free_space_passes_and_fails_on_threshold(tmp_path, monkeypatch):
    _fake_usage(monkeypatch, 50.0)
    assert check_disk_free(tmp_path, 5.0).status == PASS
    assert check_disk_free(tmp_path, 100.0).status == FAIL


def test_ceiling_is_one_petabyte():
    assert DISK_FREE_PLAUSIBLE_MAX_GB == 1_000_000.0
