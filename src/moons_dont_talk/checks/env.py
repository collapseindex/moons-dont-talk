"""Environment checks: the machine has to be able to do the job."""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from ..config import UNPINNED_REVISIONS, JobConfig
from ..findings import FAIL, NA, PASS, PHASE_PLAN, UNAVAILABLE, WARN, Finding

GB = 1024 ** 3
NVIDIA_SMI_TIMEOUT_S = 10
# 1 PB. No single training box has more free space than this; a larger
# number is a virtual filesystem lying, not a disk.
DISK_FREE_PLAUSIBLE_MAX_GB = 1_000_000.0


def check_output_dir_writable(path: Path) -> Finding:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".mdt-write-probe-{uuid.uuid4().hex}"
        probe.write_text("probe", encoding="utf-8")
        probe.unlink()
    except (OSError, NotADirectoryError, FileExistsError) as exc:
        return Finding("env-output-dir-writable", FAIL, f"cannot write to output_dir {path}: {exc.__class__.__name__}: {exc}", PHASE_PLAN)
    return Finding("env-output-dir-writable", PASS, f"output_dir writable: {path}", PHASE_PLAN, {"path": str(path)})


def check_disk_free(path: Path, min_free_gb: float) -> Finding:
    probe = path if path.exists() else _nearest_existing_parent(path)
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        return Finding("env-disk-free", UNAVAILABLE, f"could not read disk usage at {probe}: {exc}", PHASE_PLAN)
    free_gb = usage.free / GB
    if free_gb > DISK_FREE_PLAUSIBLE_MAX_GB:
        # Container overlay filesystems (seen on Modal: 8 EB "free") report
        # numbers no disk has. A check that passes on nonsense is worse than
        # one that says it cannot see. FINDINGS.md D-004.
        return Finding(
            "env-disk-free",
            UNAVAILABLE,
            f"filesystem at {probe} reports {free_gb:,.0f} GB free, which is not a real disk (container overlay?); free space not verified",
            PHASE_PLAN,
            {"reported_free_gb": free_gb, "plausible_max_gb": DISK_FREE_PLAUSIBLE_MAX_GB},
        )
    status = FAIL if free_gb < min_free_gb else PASS
    return Finding(
        "env-disk-free",
        status,
        f"{free_gb:.1f} GB free at {probe} (minimum {min_free_gb} GB)",
        PHASE_PLAN,
        {"free_gb": round(free_gb, 2), "min_free_gb": min_free_gb},
    )


def _nearest_existing_parent(path: Path) -> Path:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def detect_gpus() -> tuple[Optional[int], str]:
    """Return (gpu_count or None, how). Never imports torch unless present."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return torch.cuda.device_count(), "torch.cuda"
        return 0, "torch.cuda"
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=NVIDIA_SMI_TIMEOUT_S,
                check=False,
            )
            if res.returncode == 0:
                names = [ln for ln in res.stdout.splitlines() if ln.strip()]
                return len(names), "nvidia-smi"
        except (OSError, subprocess.SubprocessError):
            pass
    return None, "none"


def check_gpu(require_gpu: bool) -> Finding:
    count, how = detect_gpus()
    if count is None:
        status = FAIL if require_gpu else UNAVAILABLE
        return Finding("env-gpu-visible", status, "no GPU probe available (no torch, no nvidia-smi)", PHASE_PLAN, {"probe": how})
    if count == 0:
        status = FAIL if require_gpu else NA
        detail = "no GPU visible" + (" (required)" if require_gpu else " (not required; CPU job)")
        return Finding("env-gpu-visible", status, detail, PHASE_PLAN, {"gpus": 0, "probe": how})
    return Finding("env-gpu-visible", PASS, f"{count} GPU(s) visible via {how}", PHASE_PLAN, {"gpus": count, "probe": how})


def check_revision_pinned(cfg: JobConfig) -> Finding:
    m, req = cfg.model, cfg.requirements
    if not m.name:
        return Finding("env-model-revision-pinned", NA, "no model.name configured", PHASE_PLAN)
    rev = (m.revision or "").strip().lower()
    tok = (m.tokenizer_revision or "").strip().lower()
    unpinned = [k for k, v in (("revision", rev), ("tokenizer_revision", tok)) if v in UNPINNED_REVISIONS]
    if unpinned:
        status = FAIL if req.require_pinned_revision else WARN
        return Finding(
            "env-model-revision-pinned",
            status,
            f"model {m.name}: {', '.join(unpinned)} not pinned to a commit (a floating ref can change under you)",
            PHASE_PLAN,
            {"model": m.name, "unpinned": unpinned},
        )
    return Finding("env-model-revision-pinned", PASS, f"model {m.name} pinned at {m.revision}", PHASE_PLAN, {"model": m.name, "revision": m.revision})


def run_env_checks(cfg: JobConfig) -> list[Finding]:
    out = cfg.output_dir
    return [
        check_output_dir_writable(out),
        check_disk_free(out, cfg.requirements.min_free_disk_gb),
        check_gpu(cfg.requirements.require_gpu),
        check_revision_pinned(cfg),
    ]
