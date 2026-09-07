# Changelog

### v0.3.0 (2026-09-07)

A dashboard worth leaving open, and a supervisor that knows the difference
between slow, hung and broken.

- **The moon is the progress bar.** A pixel moon waxes new to full with the run,
  drawn as SVG squares on the real waxing terminator, in a twinkling starfield,
  breathing while live. The loss curve draws itself, checkpoint rules fade in,
  stat cards rise, the live badge blinks. All CSS keyframes and generated SVG:
  no script, no library, no network, one file. `prefers-reduced-motion` disables
  every animation.
- Loss chart: dashed rules at every restart and checkpoint, min/max envelope so
  a spike survives decimation, log scale past one decade, and SVG `<title>`
  tooltips that need no JavaScript.
- **Stall detection** (D-010): the threshold is a rolling median of the job's own
  step time times `run.stall_factor`, floored at `run.stall_floor_s`, with a
  separate `run.startup_grace_s` for a process that never reaches its first step.
- **Restart policy**: exponential backoff, a budget that resets after healthy
  progress, and a fail-fast rule for two consecutive attempts that produce no
  steps. `max_restarts: 0` now means zero restarts.
- Nine defects found and fixed, seven of them by surveying how other trainers
  work. See FINDINGS D-008 through D-016.

### v0.2.0 (2026-09-07)

The gate learned to fly the plane. `mdt run` takes a job past preflight and
runs it to the end, because the canary was always a training run with a cap
on it and the cap was the only thing in the way.

- `mdt run`: gate, launch, watch, resume, stop on budget, receipt. Progress
  is read from telemetry, never from what the process printed.
- `Recipe`: write `setup`, `batches`, `train_step`, `save`, `load` and mdt
  owns the CLI, the step loop, checkpoint cadence, resume and logging. No
  launcher script per project. `train.recipe: "module:attr"` in the config,
  options under `params:`, reached as `ctx.get(...)`.
- Crash recovery: a process killed mid-run relaunches from its last
  checkpoint, up to `run.max_restarts`. Proved in `tests/test_run.py` by
  killing a real process with `os._exit`.
- Budget enforcement: hours and dollars are measured as the run spends them
  and the run stops itself at `requirements.max_hours` / `max_cost_usd`.
- Run checks: `run-gate`, `run-completed`, `run-restarts`, `run-loss-finite`,
  `run-loss-trend`, `run-checkpoint-final`, `run-cost`.
- `mdt dash <receipt>`: a standalone HTML dashboard with the loss curve as
  inline SVG, the checks by phase, the attempt timeline and budget burn.
  Written and refreshed during a run. No server, no CDN, no dependencies;
  a test asserts the file contains no external references.
- `run:` config block (`max_restarts`, `resume`, `keep_last`, `seed`,
  `checkpoint_dir`, `dashboard_every_s`) and a free-form `params:` block.
- `train.command` is no longer required when `train.recipe` is set.
- Re-running a finished run reports that it is already at the target step
  instead of silently doing nothing.

### v0.1.0 (2026-08-24)

First cut. Renamed from the Moonwatch PRD (docs/PRD_v0_moonwatch_original.md).

- `mdt init | plan | gate | canary | verify` CLI, exit codes documented.
- Framework-agnostic telemetry protocol (five env vars in, JSONL events out).
- Static checks: data (presence, malformed rows, duplicates, train/val overlap,
  label balance, sequence length), config (max_steps, effective batch,
  checkpoint and eval cadence, learning rate), environment (output dir
  writable, disk free, GPU visible, model revision pinned).
- Canary: launch, exit, telemetry, progress, finite loss, loss trend, step-time
  stability, loader wait, peak memory.
- Checkpoint proof: write, restore in a fresh process, resume at the next step.
- Economics: projected runtime and cost against declared limits; cost is
  NOT ESTIMATED when no rate is given.
- Receipts with data/config/code/env fingerprints; `verify` reports VALID,
  STALE, INVALID (with field-level config diff), or TAMPERED.
- Pure-Python toy trainer as the reference protocol implementation.
- Planted-defect corpus: 22 planted cases plus a clean control, all CPU.
- Hugging Face Trainer adapter, live-tested on a tiny offline GPT-2
  (examples/hf_train.py). That test produced FINDINGS D-001 to D-003:
  `canary-loss-collapse` check, numeric config coercion, loss/step alignment.
- `canary-loss-divergence` (D-006) after a pythia-410m reproduction diverged
  250x while finite; `env-disk-free` reports UNAVAILABLE on implausible
  container free space (D-004); protocol `loss_resolution` field (D-005).
- Modal GPU example (examples/modal_gate.py), run on a T4 and an A10G.
- FINDINGS.md ledger in three series (D, O, N), CITATION.cff.
