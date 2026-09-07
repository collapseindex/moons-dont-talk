# Changelog

### v0.9.0 (2026-09-07)

The dataset stage does the three things it was standing in for.

- **Hugging Face**: list a dataset's configs and splits, then pull rows into a
  local JSONL, paged past the rows API's 100-row cap. Written as it goes, so a
  fetch that dies leaves a shorter file rather than a corrupt one. The one
  outbound request the app makes, and only on request.
- **Row editing**: change values, drop rows, save. The edit writes a **new file**
  and never touches the original, because a receipt fingerprints the data behind
  a run. Rows that do not parse are copied through rather than silently dropped.
  CSV keeps its header and column order.
- **dinostomp**, as an optional import rather than a dependency. When it is
  importable the full battery runs and its findings are shown; when it is not,
  the page says the battery did not run. A check that did not run must never
  read as a check that passed.
- `data.py` holds all three. mdt still depends on nothing but PyYAML.

### v0.8.0 (2026-09-07)

- **Models**: a tracker for everything trained in a directory, built by scanning
  receipts rather than by keeping a second record. Shows what ran, when, for how
  many steps, at what cost, with what final loss and reported metrics, whether
  the run passed its own checks, and whether the checkpoints are still on disk.
  Each row opens a detail page with the config, the fingerprints and every check.
- Receipts now carry a **metric summary**: final, lowest and highest for every
  series the trainer reported, with the step each occurred at. No "best" field,
  because whether high or low is better depends on the metric and mdt does not
  know which it has.
- `registry.py` reads receipts back into `Model` records. Bounded on depth and
  count, so a working directory with a large dataset in it does not turn the
  page into a disk walk. A gate receipt is not a model: it proves a job can
  start, it has not trained anything.

### v0.7.0 (2026-09-07)

The five stages filled in.

- **Preflight** offers two depths. The quick pass reads data, config and machine.
  The full gate also launches your trainer for a few real steps, writes a
  checkpoint, restores it in a fresh process and projects the cost, then issues a
  receipt. Results are grouped by phase, so a reader can see what kind of check
  each one is. It runs on a thread and the page polls, because the full gate
  starts a process.
- **Training** draws the loss curve live, with gradient norm and learning rate
  when the trainer reports them, using the same renderer as the dashboard so the
  picture during the run and the picture in the receipt are the same picture.
  Checkpoints appear as they land, marked complete or unfinished. There is a
  **stop button**: `run_training` takes a `should_stop` hook, and asking to stop
  ends the run WARN with the last checkpoint intact, because deciding to stop is
  not a failure.
- **Setup** lists the trainers in your directory, found by parsing the files
  rather than importing them, and offers Hugging Face, a local path, an API
  endpoint, or nothing at all as the model source.
- **After** shows what it cost as wall time, seconds per step and dollars,
  every checkpoint on disk with its size and whether the save completed, and a
  button that re-derives the receipt and reports VALID, STALE, INVALID or
  TAMPERED.

### v0.6.0 (2026-09-07)

- **Class distribution** in the dataset stage: every column that looks like a
  class, counted over the whole file rather than the preview, as a bar with the
  count and the share. A class under 5% is a WARN, because a class that rare is
  hard to learn and easy to score well on by ignoring. Columns with more than 60
  distinct values, or free text, are not classes and are not charted.
- **Approval for configs somebody else wrote.** `mdt import` marks a config as
  arriving from elsewhere; `mdt run` refuses until a person approves it; stage 2
  of the app becomes a review screen showing what runs, on what, for how long
  and at what cost. The approval is bound to the config hash, so editing one
  number afterwards voids it and names the field. Written for agent-authored
  jobs, where nobody has read the numbers yet.
- The app serves its stylesheet once from `/assets/base.css` instead of inlining
  39 KB of font into every page. Pages went from about 90 KB to 38 KB. The
  standalone dashboard still embeds everything, because it has to.
- Three server defects fixed, all found by the tests being flaky rather than by
  reading: request bodies were not always read, so closing the connection sent
  a reset instead of the response; a 302 carried no content-length; and the
  listen backlog was the default 5. `do_GET` now answers with the traceback
  instead of dropping the connection.

### v0.5.0 (2026-09-07)

The five stages, in a browser.

- **`mdt ui`**: dataset, setup, preflight, training, after, in a sidebar. Reads
  a dataset in place and previews it, writes `mdt.yaml`, runs the gate, launches
  and watches a run, and shows the receipt. Standard library only; binds to
  `127.0.0.1`; nothing is uploaded.
- The promise is restated honestly: the tool made **no network calls**, and the
  app makes **no outbound network calls**, binding to localhost so a browser can
  reach it. A test asserts no page references an external URL.
- `theme.py` holds the palette, the typeface and the moon, so the dashboard and
  the app cannot drift apart. The dashboard now reads its tokens from there.
- Nine tests drive a real server over HTTP, including a full walk from picking a
  file to a finished run.

### v0.4.0 (2026-09-07)

- **`Trainer` replaces `Recipe`.** Every other tool in the ecosystem uses
  "recipe" for a preset it ships and you copy; mdt used it for a pointer to
  your own class, which is the inverse. The config key is `train.trainer`, the
  base class is `Trainer`, the entry module is `adapters/trainer_entry`.
  `recipe:`, `Recipe` and `moons_dont_talk.recipe` all still work.
- **Fredoka**, subsetted to WOFF2 and inlined as base64, so the dashboard has
  its own typeface offline. About 20 KB per weight, two weights. SIL OFL 1.1,
  see THIRD_PARTY.md. Built by `tools/build_font.py`, not at render time.
- **The moon glows per pixel.** A blurred copy of the lit squares sits under the
  crisp ones, so light bleeds from each pixel and pools where they crowd,
  instead of one soft ring around the whole disc.
- **Gradient norm gets its own chart**, and so does learning rate, and so does
  anything else a trainer returns in the dict from `train_step`. Grad norm
  moves before the loss does, which is why it is first.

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
- `Trainer`: write `setup`, `batches`, `train_step`, `save`, `load` and mdt
  owns the CLI, the step loop, checkpoint cadence, resume and logging. No
  launcher script per project. `train.trainer: "module:attr"` in the config,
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
- `train.command` is no longer required when `train.trainer` is set.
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
