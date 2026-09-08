"""Environment checks: the machine has to be able to do the job."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from ..config import TARGET_LOCAL, UNPINNED_REVISIONS, JobConfig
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


def check_target(cfg: JobConfig) -> Finding:
    """Say which machine the checks around this one actually measured.

    Every other check in this phase reads the machine running mdt. When the run
    is going somewhere else, those readings are about a laptop and the run is on
    an A100 box, so they are not evidence about the job. That is UNAVAILABLE,
    which is the honest status: the check applies, and the evidence is missing.
    """
    target = cfg.environment.target
    device = (cfg.environment.device or "").strip()
    named = f" ({device})" if device else ""
    if target == TARGET_LOCAL:
        return Finding("env-target", PASS,
                       "running here, so the machine checks measure the machine that will do the work",
                       PHASE_PLAN, {"target": target, "device": device or None})
    return Finding(
        "env-target", UNAVAILABLE,
        f"declared to run on {target}{named}; the machine checks below measured this machine, "
        f"which is not that one. Run the gate on the target to check it.",
        PHASE_PLAN, {"target": target, "device": device or None},
    )


def check_device_count(cfg: JobConfig) -> Finding:
    """The device count is a multiplier twice over, and neither shows in a loss curve.

    `num_devices` scales the projected cost and the effective batch size. Get it
    wrong and the budget is wrong by that factor and the batch the gate reports
    is not the batch that trains. FINDINGS.md D-011 was this shape.
    """
    declared = cfg.train.num_devices
    local = cfg.environment.target == TARGET_LOCAL
    count, how = detect_gpus()
    facts = {"declared": declared, "visible": count, "probe": how,
             "target": cfg.environment.target}

    if count is None:
        return Finding("env-device-count", UNAVAILABLE,
                       f"{declared} device(s) declared; nothing here can count GPUs "
                       f"(no torch, no nvidia-smi), so the number was not checked",
                       PHASE_PLAN, facts)
    if count == 0:
        if not local:
            # Not the target machine, so nothing here is evidence either way.
            # NA would claim the question does not apply, and it does.
            return Finding("env-device-count", UNAVAILABLE,
                           f"{declared} device(s) declared for {cfg.environment.target}; no GPU "
                           f"visible here and this is not the target, so the number was not "
                           f"checked. Cost and effective batch use the declared {declared}",
                           PHASE_PLAN, facts)
        if declared > 1:
            return Finding("env-device-count", FAIL,
                           f"{declared} device(s) declared and no GPU visible on this machine; "
                           f"cost and effective batch are both computed for {declared}",
                           PHASE_PLAN, facts)
        return Finding("env-device-count", NA,
                       "1 device declared and no GPU visible; env-gpu-visible covers that",
                       PHASE_PLAN, facts)
    if count == declared:
        return Finding("env-device-count", PASS,
                       f"{declared} device(s) declared and {count} visible via {how}",
                       PHASE_PLAN, facts)

    factor = declared / count
    if local:
        return Finding("env-device-count", FAIL,
                       f"{declared} device(s) declared, {count} visible via {how}. "
                       f"The projected cost and the effective batch are both off by {factor:.3g}x",
                       PHASE_PLAN, facts)
    return Finding("env-device-count", UNAVAILABLE,
                   f"{declared} device(s) declared for {cfg.environment.target}; this machine has "
                   f"{count} via {how} and is not the target, so the number was not checked. "
                   f"Cost and effective batch use the declared {declared}",
                   PHASE_PLAN, facts)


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
        check_target(cfg),
        check_output_dir_writable(out),
        check_disk_free(out, cfg.requirements.min_free_disk_gb),
        check_gpu(cfg.requirements.require_gpu),
        check_device_count(cfg),
        check_revision_pinned(cfg),
    ]
