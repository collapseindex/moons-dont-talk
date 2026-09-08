# Changelog

### v0.22.0 (2026-09-08)

Documentation caught up with the app, and one of the corrections matters.

- **The privacy notice was understating itself.** It named a Hugging Face fetch
  as the one thing that leaves your machine. That moved to `mdt data --hf` when
  the dataset page went, so the served app now has no code that can reach the
  network at all. The notice says so, and a test asserts it by checking that
  nothing the server imports can open a connection: the notice promises two
  tests, so there are two tests.
- The Guide describes the app that exists: who does what (agent, mdt, browser),
  the two surfaces, the moon and the three thresholds it measures, the trainer
  contract and its capabilities, approval, rented compute, and families.
- The README's app section described a five-stage wizard. It now shows the run
  page, including what the terminal looks like with the supervisor's decisions
  cut into the step stream, and says plainly that nothing is set up in the
  browser.
- "The dataset stage, in detail" became "Looking at a dataset", which is
  `mdt data`. The commands table gained it. The quick start shows the two
  terminals: `mdt run` in one and `mdt ui` in the other.
- [AGENTS.md](AGENTS.md) is in the docs list.

### v0.21.0 (2026-09-08)

The run page becomes a ticker, two graphs and a terminal.

- **The page attaches to a run it did not start.** The agent runs `mdt run` in a
  terminal, so the browser has to be able to follow something it never launched.
  Everything it needs was already on disk; the supervisor now writes its
  decisions to a JSONL beside the trainer's telemetry, and `attach.py` reads
  both back into a `RunResult`, which is the shape every renderer already takes.
- **One control.** The Start button is gone: the agent starts runs. Stop works
  for a run this process never launched by leaving a file where the supervisor
  already looks, which costs it one stat per poll.
- The page is a six-cell ticker (elapsed, cost, step, loss, gradient,
  checkpoints), the moon, the charts, and a terminal. The terminal merges the
  supervisor's decisions into the step stream in order, the way a shell shows
  them, so nothing has to be joined up by timestamp across two panels.
- The receipt, the verification, the checks, the checkpoint table and the
  separate timeline are gone from the run page. They are about a run that is
  over, so they live with the run in Models. **Verify moved with them** and now
  works on any receipt in the workspace rather than only the last one.
- Elapsed comes from the telemetry's own timestamps when there is no supervisor
  record, because summing the step times leaves out everything between them.

### v0.20.0 (2026-09-08)

- **Fixed: a re-run that trained nothing looked exactly like one that did.** A
  run whose checkpoint is already at the target launches no trainer and produces
  no weights. It reported `400 / 400` with a PASS verdict, in a table beside the
  run that did the work, and the only difference was an em dash in the loss
  column. Two of the three runs in the first real workspace were this. They are
  tagged **trained nothing** now, their outcome says so instead of quoting a
  wall time of 0.00 h, and the Runs number says how many of them there were.
- **Fixed: the KPI strip had no CSS**, so four numbers rendered as four stacked
  blocks down the page. One `.kpis` grid, used by both Models and the run
  outcome.
- The run page stops repeating itself: the outcome no longer opens with a second
  hero saying `400 / 400` under a moon already saying `400 / 400`. The numbers
  sit directly under the moon card.
- Wall time reads in a unit that has digits in it: `0.00 h` for a two-minute run
  is a number that stopped carrying information.
- Added `lineage.purpose` and `lineage.note`, for the agent to say what a run
  was for and why. Free text, declared like the rest of lineage, shown beside
  the run in Models.

### v0.19.0 (2026-09-08)

The app collapses to the two things a browser is for.

- **Run and Models, plus a Guide.** Plan, Preflight and Result are gone. Setting
  a job up is the agent's half, in a terminal, before anybody opens a page; and
  Result was Run after it stopped, which is the same page saying "the record is
  ready to inspect" and offering a link to the record. Eight retired URLs
  redirect to `/run`.
- Added [AGENTS.md](AGENTS.md): how a coding agent drives mdt, what the exit
  codes mean, why UNAVAILABLE is not a pass, the config keys that are wrong
  twice over, the trainer contract and its capabilities, and what never to do.
- Added `mdt data`: rows, columns, class balance, the checks, and the dinostomp
  battery, with `--hf` to fetch from Hugging Face. The dataset page went, so the
  work it did moved to where the agent is rather than being deleted with it.
- **A terminal on the run page.** One line per step with the loss, the gradient,
  the epoch and the rate, the way it reads in a shell. Telemetry carries the
  epoch and the batch within it now, because only the trainer knows them.
- **The moon goes red when the run leaves its envelope**, and says which
  threshold it crossed and by how much: a loss that stopped being a number, a
  loss above its own minimum by more than `max_loss_blowup_factor`, or a
  gradient norm well past its own recent median. All three already existed as
  numbers in the config, so the moon is measuring rather than sensing.
- Approval moved onto Run, in front of the Start button it protects.
- Removed `pages_setup.py` and `pages_dataset.py`, the dataset and Hugging Face
  routes, and the pages nothing could reach.

### v0.18.0 (2026-09-08)

- **Fixed: the loss chart had no styling in the app.** Its rules lived inside
  the dashboard's own stylesheet and the run page never included them, so the
  browser drew the SVG in defaults. Default SVG fill is black, which made the
  min/max band a black blob, the line a black fill rather than a line, and the
  forty invisible hover targets forty black dots. `CHART_CSS` is one definition
  now, used by the dashboard and the app, so the picture during the run and the
  picture in the receipt cannot style differently.
- The chart's reveal animation stays with the dashboard, which is opened once.
  The run page redraws the chart on every poll and would have replayed it a few
  times a second.
- Y-axis labels lost four significant figures of noise: `0.05117` reads
  `0.051`. The last x label is anchored to the end of the axis instead of being
  centred on it and clipped in half, and the right padding grew to fit it.
- **A finished run swaps Start for Review.** "Start the run" sat there enabled
  next to a separate "Review the run" button, and starting is how you throw
  away what just happened. Starting another run brings the button back.

### v0.17.0 (2026-09-08)

- **Removed the row editor.** It only ever reached the preview, so on a 41,669
  row file you could edit the first ten and save the result as your training
  data. That is not cleaning a dataset, it is editing an arbitrary slice of one
  while looking like cleaning, which is the shape of mistake the rest of this
  tool exists to catch. Gone with it: `POST /api/dataset/edit`,
  `data.apply_edits`, and the drop and cell controls.
- The preview stays and is read-only. Seeing the first rows answers "is this
  the shape I think it is", which was always the useful half, and the panel now
  says so: a look at the shape, not the whole file. The battery under Quality
  is what judges all of it.

### v0.16.0 (2026-09-08)

The Data square answers for itself, and the page under it goes away.

- **Fixed: dropping a file gave no confirmation.** The square kept saying "Drop
  a dataset here" while the detail filled a region below the grid, so the only
  way to see that a drop had worked was to change page and come back. Both
  `/api/dataset` and `/api/dataset/stomp` return the rendered square now, so the
  confirmation comes from whatever counted the rows rather than from a second
  implementation of the same summary in JavaScript.
- The region below the grid is gone. The detail lives in a sheet the square
  opens, with two panels: **Quality** (the quick checks and the dinostomp
  battery) and **Rows** (the class distribution, the preview and the row
  editor). The square's buttons are **Quality check**, **See the rows** and
  **Use different data**.
- **Running the battery updates the square.** Its verdict replaces the
  `dinostomp` check, which reports UNAVAILABLE until it has run, so the checks
  line goes from `6 pass` to `7 pass · battery 98 checks: 0 fail, 0 warn, 16
  pass, 82 n/a`. A check that has run must not keep reading as one that did not.
- The square shows the workspace-relative name with the full path on hover,
  because an absolute path is mostly the part you already know and it pushed the
  number you came for off the row.

### v0.15.0 (2026-09-08)

Data and Plan become one category, and the app grows a Guide and a footer.

- **Data is a square on Plan, not a page.** The dataset and the config arrive
  together as one job when an agent brings them, and the record model already
  made a dataset snapshot part of a run rather than a sibling of one. Four
  categories now: Plan, Preflight, Run, Result.
- Plan is a 2x2 grid: **Data**, **Model**, **Training**, **Machine**, with the
  advanced drawer set off below it. The budget
  folds into Machine, which already held the rate, because the box and what it
  costs are one thought and the limits are what you do about it. The output
  folder moves to Training. Advanced settings stay in a drawer under the grid.
- The Data square has two states: a summary of what is bound to the run (file,
  rows, columns, class balance, checks) when there is one, and the drop box when
  there is not. The rows, the editor and the dinostomp battery open below the
  grid, because the deepest surface in the app does not fit in a square.
- `/data` joins `/dataset`, `/setup`, `/training` and `/after` in redirecting.
- Added a **Guide** page beside Models: the four categories, the three rules the
  tool follows, writing a trainer, capabilities, what happens when a machine
  writes the job, and how families and diffs work.
- Added a footer on every page with **Privacy**, **License** and **Terms**,
  opening in a dialog. The privacy notice names the single outbound request the
  app can make and says there is no telemetry; a test asserts both that the
  notice names it and that no page carries an outbound reference.
- **Fixed:** the dataset script and the plan's save script both declared `esc`.
  Separate `<script>` blocks share one script scope, so the browser refused to
  parse the second and skipped it whole: the drop box, drag and drop, the file
  picker, the Hugging Face pane, the row editor and the battery all stopped
  existing, on a page that still returned 200 with every test green. Page
  scripts are scoped now and reach outside only through the `window.x` handlers
  the dispatcher calls. A test runs every script of every page in one context,
  the way a browser does; `node --check` had been parsing each block alone,
  which is why it passed two that cannot coexist.
- **Fixed:** the Output folder field was `id="out"` and so was the dataset's
  output area. Putting them on one page made two elements share an id, so
  `getElementById('out')` would have written the dataset preview, its checks and
  its errors into a text input, silently. The field is `output_dir` now, and a
  test asserts no page repeats a DOM id.

### v0.14.0 (2026-09-08)

Respec step 4 of [docs/RESPEC.md](docs/RESPEC.md): the first optional `Trainer`
capability, and the first check that measures the model rather than reading the
config.

- Added `Trainer.probe_step(ctx, micro_batch)`, optional. A trainer that
  implements it gets `memory-micro-batch`, which searches for a batch size that
  fits with the headroom you asked for. A trainer that does not gets
  UNAVAILABLE naming the method, because whether the size fits is then unknown
  rather than fine.
- Added `probe:` to the config (`micro_batch`, `min_headroom_pct`,
  `max_probes`, `timeout_s`) and the `memory` phase. Probing launches the
  trainer, so it runs in `mdt gate --full` only: the quick pass still touches
  no accelerator.
- Each probe is its own process (`adapters/probe_entry.py`), because an
  out-of-memory error is not something you recover from inside the process that
  hit it. An OOM is told apart from a bug by what came out, and a probe that
  raised for any other reason is UNAVAILABLE rather than "this size does not
  fit", which would silently shrink a batch size because of a typo.
- **Fixed [D-017](FINDINGS.md#d-017): the full gate could not launch a
  `Trainer` job at all.** The canary read `train.command`, which a trainer-only
  config does not set, so it launched the string `"None"` and every canary and
  checkpoint check failed for a reason that had nothing to do with the job. The
  canary exists to catch a trainer that does not run and it could not run a
  `Trainer`. Found while wiring the probe into the same phase. `build_command`
  and a new `trainer_env` are now the single source for both `mdt run` and the
  canary.
- **Fixed:** a finding whose phase had no entry in the UI's `PHASE_TITLES` was
  dropped from the Preflight page, so a new check could run, land in the
  receipt, and never appear on the page that exists to show it. A test now
  asserts every declared phase has a title.

### v0.13.0 (2026-09-07)

Respec step 3 of [docs/RESPEC.md](docs/RESPEC.md): a receipt learns where it came
from, and two receipts become a diff.

- Added `lineage:` to the job config (`family`, `version`, `parent`) and
  `lineage` plus `dataset_snapshot` to every run receipt. The snapshot carries
  the training file's id, size and row count, so a comparison can say "+240
  rows" rather than "the hash moved". Rows come from the check that counted
  them: a run whose data was never read reports nothing rather than a number
  nobody measured.
- Lineage is declared, never inferred. mdt can see two runs share a checkpoint
  directory; it cannot see intent, and guessing would put a claim in a record
  that holds measurements. An undeclared run is a root.
- Added `registry.families`, `registry.ancestry`, `registry.children` and
  `registry.diff`. The Models page groups by family, a run's page shows its
  ancestry and offers every sibling for comparison, and `/models/<a>/vs/<b>`
  renders the diff: data, settings, effective batch, metrics, outcome, code and
  environment.
- **The diff states no cause.** It reports what moved between two runs and stops
  there, and a test asserts the words "likely", "probably", "because", "caused"
  and "due to" never appear in one. A hypothesis set in the same type as a
  measurement is how a record stops being worth anything.
- The acceptance test is section 5.5 of the Moondream card reader report, whose
  every finding is a comparison between two runs that a person produced by
  reading six result files by hand.

### v0.12.0 (2026-09-07)

Respec step 2 of [docs/RESPEC.md](docs/RESPEC.md): the supervisor's decisions
become first-class events instead of log lines.

- Added `Event` and `RunResult.events`. Every decision `mdt run` already made
  for a stated reason now records that reason and the numbers behind it:
  approval, the gate, resuming, each attempt starting and ending, checkpoints,
  trainer errors, stalls, budget stops, restarts, and each way of giving up.
- `run_training` takes `on_event`, so a caller sees the timeline while the run
  is going rather than after it. The Run page renders it live and the Result
  page renders it from the receipt.
- Events carry the trainer's own timestamp where telemetry reported one.
  Reading telemetry in polls would otherwise stack a minute of checkpoints at a
  single instant and report the poller instead of the run.
- Every event opens onto its evidence. A stall carries the quiet time, the
  job's typical step, and the threshold those produced; a restart carries the
  checkpoint it returned to and the restart budget.
- The restart evidence is `restarts_since_progress`, not `restarts_used`: an
  attempt that makes progress earns the budget back, so the second name would
  have put a misleading number in front of a person reading the timeline.

### v0.11.0 (2026-09-07)

Respec step 1 of [docs/RESPEC.md](docs/RESPEC.md): the app becomes the record of
a model rather than the wizard that configures one.

- **The five stages are now record categories:** `Data`, `Plan`, `Preflight`,
  `Run`, `Result`. Stage gating is gone. Nothing waits on anything, no category
  is locked, and the numbering ("Stage 03 / 05", the numerals in the sidebar) is
  removed. A mark beside a category means it holds something, which is a fact
  about the record rather than a permission.
- `Session.stage_ready` and `Session.waiting_on` are deleted; `stage_done` is now
  `recorded`. The old URLs `/dataset`, `/setup`, `/training` and `/after`
  redirect to `/data`, `/plan`, `/run` and `/result`.
- The review screen for an agent-written config is marked `NEEDS REVIEW` rather
  than being a differently-titled page.
- Added [docs/RESPEC.md](docs/RESPEC.md), the accepted direction: what mdt owns,
  what it does not (it does not become a compute broker), probes as optional
  `Trainer` capabilities, append-only history, and the rule that a measurement
  and an inference may not wear the same typeface.

### v0.10.0 (2026-09-07)

- Added `environment:` to the job config (`target`, `device`) and a **Where it
  runs** section in Setup carrying it alongside the device count and the hourly
  rate. mdt still runs where you start it; declaring a provider is what lets the
  gate say which machine its readings describe.
- Added `env-target` and `env-device-count`. A run declared for another machine
  reports UNAVAILABLE rather than PASS, and a local run that declares more
  devices than exist now fails instead of projecting a cost off by that factor.
- **Fixed:** saving Setup rebuilt `mdt.yaml` from the form's fields, so opening
  the page and pressing Save with nothing edited dropped `max_seq_len`,
  `run.max_restarts`, `run.stall_factor`, the disk floor and the eval split, and
  reset `train.num_devices` to 1. Devices multiply both the projected cost and
  the effective batch, so an 8 GPU job was priced and batched as one. Saving now
  folds the form into the config already on disk.
- **Fixed:** pages over 64 KB arrived truncated about one request in twenty. A
  single write larger than the socket send buffer intermittently loses its tail
  on Windows loopback; the response is now written in 16 KB pieces.
- The training moon drifts and its stars sparkle in every state, not only while
  a run is going. Running keeps a larger, faster, tilted hop so the two still
  read differently. Reduced motion stills the scene.
- Stage 1 is the drop box and nothing else: the working-directory path field,
  the directory browser, the `/api/files` route and the 01/02/03 strip are gone.

#### Appearance and pixel art

- Added a custom animated pixel moon README banner and a static alternative.
- Added distinct animated scenes for Check, Prove, Setup, After, and Models.
  Matched the sidebar moon to Dataset and updated the app brand to moons dont talk.
- Replaced the smooth dataset crescent with the shared pixel moon and added
  consistent decorative pixel animations across the workspace and model library.
- Polished Preflight, Training, and After with unnumbered titles and clearer
  actions and empty states. Added a local pixel moon animation during training,
  respecting reduced motion, and fixed status polling when returning to a run.
- Corrected the info buttons' inherited minimum height so they stay circular.
- Redesigned Setup with section icons, accessible field help, a visible budget,
  and collapsible advanced settings. Preserve custom trainer selections and
  empty parameter dictionaries when reopening Setup.
- Refined the training UI with a persistent workspace header, stage navigation,
  clearer typography, spacious forms, and responsive layouts.
- Added a browser-local Light / Dark / System appearance preference, applied
  before first paint and shared between app pages.
- Simplified dataset onboarding and added explicit keyboard labels and focus
  states. Kept dataset actions, gate behavior, approvals, and receipts unchanged.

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
