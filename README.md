<!-- pixel-banner:start -->
![moons dont talk: a floating pixel moon with twinkling stars.](data/exports/readme/20260907_171230_readme-banner_pixel-moon_1200x360_s42.gif)

[View the still banner](data/exports/readme/20260907_171230_readme-banner_pixel-moon_1200x360_s42.png)
<!-- pixel-banner:end -->

# 🌙 moons-dont-talk

**Moons don't talk. Receipts do.**

<sub>v0.17.0 · Apache-2.0 · [what it found](FINDINGS.md) · [changelog](CHANGELOG.md) · [citation](CITATION.cff)</sub>

A training run is a launch. Almost nobody runs the preflight, and almost
nobody keeps the flight recorder either.

`mdt gate` checks the job before the accelerators get it. `mdt run` gates it
and then flies it: driving the steps, writing checkpoints, picking the run
back up from one when the process dies, stopping at the budget you declared,
and leaving a receipt and a dashboard for what actually happened.

## What it found

The gate was built in a day and tested the same day on a live Hugging Face
`Trainer`, a rented T4, a rented A10G, and a 410m-parameter reproduction. Every
one of those found something, and **sixteen of the first nineteen ledger
entries are against this tool**:

- an absurd learning rate did not produce NaN; it saturated the weights and the loss read exactly 0.0000, which the gate cleared ([D-001](FINDINGS.md#d-001), [O-001](FINDINGS.md#o-001))
- YAML read `1.0e9` as a string and a check crashed instead of judging ([D-002](FINDINGS.md#d-002))
- the disk check passed on **8 exabytes** of free space reported by a container overlay ([D-004](FINDINGS.md#d-004))
- the collapse floor was finer than `Trainer` can report; it logs loss to four decimals ([D-005](FINDINGS.md#d-005))
- a loss that exploded 250x while staying finite only earned the soft "did not improve" WARN ([D-006](FINDINGS.md#d-006))
- pythia at lr 5e-4, full fine-tune: 160m saturates to 0.0 on an A10G, 410m diverges to 2,211 on CPU with held-out loss 12,076 ([O-002](FINDINGS.md#o-002))
- the first receipt `mdt run` ever wrote failed its own `mdt verify` as TAMPERED: a field was added to the body after the digest was taken ([D-007](FINDINGS.md#d-007))
- a resumed run re-trained on batches it had already done: 20 steps covered 12 distinct batches, and nothing reported it ([D-008](FINDINGS.md#d-008))
- a checkpoint killed halfway through was treated as resumable, because "not empty" was standing in for "complete" ([D-009](FINDINGS.md#d-009))
- a hung trainer was polled forever, because "stalled" and "slow" look identical without the job's own pace to compare against ([D-010](FINDINGS.md#d-010))
- the gate printed `effective batch = 32` for a job that trained at 8, because `grad_accum` was read by a check and by nothing else ([D-011](FINDINGS.md#d-011))
- every restart row in every receipt recorded where the attempt ended in the field for where it started ([D-012](FINDINGS.md#d-012))
- a resumed run drew a loss curve that folded back on itself, and a run with a custom checkpoint directory failed its own checkpoint check ([D-013](FINDINGS.md#d-013), [D-014](FINDINGS.md#d-014))
- the dashboard's own decimation deleted the loss spikes the tool exists to catch ([D-015](FINDINGS.md#d-015))

Each is one entry in **[FINDINGS.md](FINDINGS.md)** with the record and the
command that reproduces it.

| series | count | what it records |
|---|--:|---|
| **D** | 16 | defects in moons-dont-talk itself |
| **O** | 2 | observations about real training runs |
| **N** | 2 | negative results and proposed checks, recorded rather than dropped |

Every D entry is the same shape: a check passing on something it had not
verified. That is the failure class the whole tool exists to catch, and the
ledger says it caught it in itself first.

## Run it, don't just gate it

Every training project grows its own launcher: an argument parser, a step
loop, a checkpoint cadence, resume logic, a run directory, a logger. It is
the same script every time and it is subtly different every time, which is
why the bug is always in the part you did not port over.

`mdt run` owns that part. You write the model:

```python
from moons_dont_talk import Trainer

class Mine(Trainer):
    def setup(self, ctx):
        self.model = build_model()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=ctx.get("lr", 2e-4))

    def batches(self, ctx):
        rows = load_rows(ctx.get("data"))
        random.Random(ctx.seed + ctx.epoch).shuffle(rows)
        for i in range(0, len(rows), ctx.group):
            yield rows[i:i + ctx.group]

    def train_step(self, ctx, batch):
        loss = compute_loss(self.model, batch)
        loss.backward(); self.opt.step(); self.opt.zero_grad()
        return float(loss)

    def save(self, ctx, path):  torch.save(self.model.state_dict(), path / "m.pt")
    def load(self, ctx, path):  self.model.load_state_dict(torch.load(path / "m.pt"))
```

Point the config at it and never write a launcher again:

```yaml
train:
  trainer: "train_mine:Mine"
  max_steps: 400
  checkpoint_every: 50
run:
  max_restarts: 3       # relaunch from the last checkpoint when a process dies
  keep_last: 3
params:
  lr: 2.0e-4            # reaches the trainer as ctx.get("lr")
```

```bash
mdt run                 # gate, then run, then receipt
```

```
[run]
  PASS  run-gate                     16 static checks passed before launch
  PASS  run-completed                reached step 400 of 400
  PASS  run-restarts                 ran without a restart
  PASS  run-loss-finite              all 400 losses finite (first 0.6931, last 0.1530)
  PASS  run-loss-trend               loss fell 0.6931 -> 0.1530
  PASS  run-checkpoint-final         last checkpoint on disk is step 400
  PASS  run-cost                     $0.00 over 0.00 h of $5.00
run: 400 steps of 400 in 0.00 h, $0.00
dashboard: runs/trainer/mdt/run/20260907_033306_dashboard.html
receipt: mdt_d5ba0e
verdict: PASS: the run finished and the receipt says so.
```

Three things happen there that a hand-written launcher usually skips:

- **A crash resumes.** The process is killed at step 12 with no chance to
  clean up, and the run picks up from the last checkpoint and finishes. That
  is the preempted-GPU case and it is the reason checkpoints exist.
  `tests/test_run.py` kills a real process to prove it.
- **A hang dies.** "Stalled" is measured against the job's own pace, a rolling
  median of its step time, so a slow trainer is left alone and a wedged one is
  killed. A run that has not produced its first step yet is a different fault
  and says so.
- **A broken job fails fast.** Two attempts in a row that produce no steps at
  all is a typo or a missing file, not a bad machine, and retrying it at
  machine speed helps nobody. Restarts also back off, and the budget is earned
  back by healthy progress, so three real glitches spread over twelve hours do
  not cost the same as three instant crashes.
- **The budget is enforced, not projected.** Hours and dollars are measured
  while the run spends them and the run stops itself at your limit. A
  projection nobody checks is a wish.
- **A failed run still gets a receipt.** Whatever happened is written down,
  including the runs that did not finish.

Any trainer that speaks the protocol works with `mdt run` too; the trainer is
the shortcut, not the requirement. Keep using `train.command` and the
Hugging Face adapter if you already have a trainer.

## The app

```bash
mdt ui                      # http://127.0.0.1:8765
mdt ui --dir ./myjob --port 9000
```

The workspace keeps the five stages in view, with a compact navigation bar on
small screens, a persistent Light / Dark / System appearance setting, and a
workspace header that keeps the current job identifiable. The dataset screen
separates choosing a local file, fetching from Hugging Face, and inspecting a
path that already exists. Keyboard focus is visible, and reduced-motion settings
are respected. Appearance is stored in this browser; it does not alter the job.

Setup groups the model, training settings, where it runs, and the budget into
separate sections.
Every setting has an information button: hover, focus with the keyboard, or tap
to read what it does. Advanced settings hold the seed, gradient accumulation,
model revision, and custom parameters. Saving writes the config for review
before moving to Preflight; it does not launch training.

Preflight separates a quick static check from a real canary run. Training keeps
the run controls, progress, and activity together, with a pixel moon companion
that floats and blinks while training is active. Returning to the page reconnects
to the running job. Reduced-motion preferences disable the animation. After
brings the receipt, costs, checkpoints, and checks together for review.

Pixel moons and stepped star animations carry through every workspace page,
including the dataset drop zone and the model library. These decorations do not
represent run progress. Reduced-motion settings turn off their movement.

Each workflow has its own animated pixel scene: a scanning plan, a canary rocket,
setup controls, a receipt, and a model shelf. The visible app brand is
**moons dont talk**; package names and commands retain their existing spelling.

### Where it runs

Setup asks where the run will happen, because most runs do not happen on the
machine you plan them on. **Compute** is `local`, `modal`, `runpod` or `other`,
**Devices** is how many accelerators the run gets, **Rate** is what one of them
costs per hour, and **Accelerator** is an optional label like `A100-40GB` that
is recorded and never verified.

```yaml
train:
  num_devices: 8          # multiplies projected cost and effective batch
environment:
  target: modal           # local | modal | runpod | other
  device: "A100-40GB"     # optional label, recorded on the receipt
```

mdt does not launch anything remotely and this does not make it. To train on a
provider, install mdt in the image and run `mdt run` there; see
[On a rented GPU](#on-a-rented-gpu). What the declaration buys you is that the
numbers are right and the gate says which machine it measured:

- **`num_devices` is a multiplier twice over.** It scales the projected cost and
  the effective batch size. Setup shows the count next to the number of GPUs
  visible on this machine, and `env-device-count` fails when a local run
  declares more than exist.
- **`env-target` reports which machine the other checks read.** When the target
  is not `local`, the disk, GPU and device checks measured your laptop and the
  run is going somewhere else, so they are `UNAVAILABLE`, not `PASS`. A check
  that could not run must never read as one that passed. Run the gate on the
  target to actually check it.

Saving folds these into the config that is already there. Setup shows a subset
of what a job config can hold, and anything it has no field for, such as
`max_seq_len`, `run.stall_factor` or an eval split, is carried through untouched.


Four categories in a sidebar. Not a wizard: there is no step 3 of 4, nothing is
locked until something earlier finishes, and every entry is reachable at any
time. By the time somebody opens this app the run has usually been prepared
elsewhere, so what they want is the record. See [docs/RESPEC.md](docs/RESPEC.md).

| category | what it holds |
|---|---|
| **Plan** | the whole job in four squares: **Data** (the file or the Hugging Face pull, the rows, the columns, the class balance, with the preview and the dinostomp battery in a sheet the square opens), **Model**, **Training** and **Machine**. Becomes a **review screen** marked `NEEDS REVIEW` when somebody else wrote the config |
| **Preflight** | what was proved, and what could not be: the quick pass, or the full gate that launches your trainer for real steps, proves the checkpoint restores in a fresh process, and measures what fits |
| **Run** | what happened, as it happens: the moon, the loss curve, gradient norm, the checkpoints as they land, the [timeline](#the-timeline), and a stop button |
| **Result** | whether it actually worked: what it cost, the checkpoints on disk, every check, and a button that re-derives the receipt |

Data and Plan were separate pages until v0.15.0. They merged because the dataset
and the config arrive together as one job when an agent brings them, and because
a dataset snapshot was always part of a run rather than a sibling of one. The
Data square is a summary when something is bound to the run and the intake when
nothing is: showing a drop box to somebody whose data is already chosen is
asking a question that has been answered.

A mark beside a category means it holds something. It is a fact about the
record, not a permission. An empty category says what would fill it, which is
more use than a locked one saying to come back later.

The wizard's URLs (`/dataset`, `/data`, `/setup`, `/training`, `/after`) redirect
to the ones that replaced them, so a saved link still lands somewhere.

Beside the four, off the path: **Models** and **Guide**. Every page carries a
footer with **Privacy**, **License** and **Terms**, which open in place. The
privacy notice names the one thing that ever leaves your machine, a Hugging Face
fetch you ask for by name, and a test asserts no page carries an outbound
reference of any kind.

**Models**: everything you have trained in
this directory, read back off the receipts, grouped into families with their
[ancestry and diffs](#lineage-and-the-diff-between-two-runs). There is no separate database,
because a receipt already records the data, config, code and environment behind
a run, so the list cannot drift from what happened. Each row links to what that
run was, what the trainer reported, whether the weights are still on disk, and
every check it passed or failed.

The page says plainly what it is not: these numbers describe runs, not quality.
Loss is not comparable across objectives, and a metric a trainer reports about
itself is a claim rather than a measurement. Metrics are carried as final,
lowest and highest with no "best" column, because whether high or low is better
depends on what the number means and mdt does not know.

Trainers in the sidebar's directory are found by **reading the files, never
importing them**. Listing what is in a directory should not run what is in it,
which is the same refusal dinostomp makes with `--trust-code`. Subclass chains
inside a file are followed; chains across files are not, because resolving those
means resolving imports, which means running them.

### The timeline

Every decision the supervisor makes is an event with the evidence behind it, on
Run while the job is going and on Result forever after. A run that died and
picked itself up reads like this:

```
00:01           Gate cleared 12 checks before launch
00:01           Attempt 1 launched from scratch
00:02        5  Checkpoint written at step 5
00:02       10  Checkpoint written at step 10
00:02  !    11  Attempt 1 ended with exit code 9 at step 11
00:02  !    10  Restarting from step 10 after attempt 1 exited 9
00:02       10  Attempt 2 launched, resuming from step 10
00:03       20  Attempt 2 ended with exit code 0 at step 20
00:03       20  Run ended at step 20 of 20
```

Opening a row shows what the decision was based on. "Restarting" carries the
attempt, why it ended, the backoff, the restarts used since the last progress,
the limit, and which checkpoint it went back to. "Treated as hung and killed"
carries how long it had been quiet, the job's own typical step time, and the
threshold those two produced, because a hang is only distinguishable from
slowness by the job's own pace.

Events are recorded for: approval refused or granted, the gate clearing or
blocking, resuming from a checkpoint on disk, each attempt starting and ending,
each checkpoint written, a trainer error, a stall, a budget or a person stopping
the run, each restart, each reason for giving up, and the end of the run.

They are stamped with the trainer's own time where the trainer reported one.
The supervisor reads telemetry in polls, so four checkpoints written over a
minute arrive in a single read; timing them by the read would stack them at one
instant and the timeline would be reporting the poller rather than the run.

Events go into the receipt, so the record survives the process that made it.


### Lineage, and the diff between two runs

Every finished run writes a receipt fingerprinting its data, config, code and
environment. Two receipts are therefore enough to say what changed between two
runs, which is the question people actually ask.

Declare where a run sits in a model's history:

```yaml
lineage:
  family: card            # a name shared by every version
  version: r3             # what this one is called
  parent: mdt-20260906... # the receipt id this run descends from
```

Lineage is declared, never inferred. mdt can see that two runs share a
checkpoint directory; it cannot see that you meant one to continue the other,
and guessing would put a claim in a record that exists to hold measurements. A
run with no declared parent is a root, which is true. Runs with no declared
family are grouped by what they trained.

The Models page groups by family. A run's page shows its ancestry and offers a
comparison against every sibling. `/models/<a>/vs/<b>` is the diff:

```
r1 → r2

Data       rows      100 → 340   (+240 rows)
           snapshot  ds_9f2a1c… → ds_4be07d…
Settings   train.learning_rate  0.0002 → 5e-05
           effective batch      4 → 12
Metrics    value     0.31 → 0.52   +0.21
Outcome    steps     10 → 20
```

**A difference is not a cause, and the page says so.** Two runs usually differ
in more than one way, and the one you notice is not necessarily the one that
mattered. The diff reports what moved and stops there. It will not tell you the
regression came from the new rows: that is a hypothesis, and a hypothesis set in
the same type as a measurement is how a record stops being worth anything. To
test a suspicion, change that one thing and run it again. The next diff is the
experiment.


### When a machine writes the job

An agent can now write a whole training run: the trainer, the config, the budget.
That is useful, and it moves the risk. The person paying for the GPU did not
choose the numbers and may not have read them, and a config is a quiet place for
a mistake because every field looks equally reasonable.

So a config that arrives from somewhere else is inert until a person approves it:

```bash
mdt import job/mdt.yaml --by "claude, session 4a1" --note "moondream lora, run 4"
mdt ui            # stage 2 is now a review screen: what runs, on what, for how long, at what cost
mdt approve       # or approve from the terminal, after it prints the same summary
mdt run           # refuses until then, and says so
```

The approval is bound to the exact bytes that were on the screen. Change one
number afterwards and it voids itself and names the field that moved, the same
way `mdt verify` treats a receipt. It is a record of what a person read and
agreed to, not a signature and not a security control, and the README says so
rather than implying more.

The review screen deliberately does not let you edit while approving. If the
reviewer can change the numbers in the same motion as accepting them, the
approval stops meaning "I read this".

### The dataset stage, in detail

**Hugging Face.** Give a dataset id, pick a config and split, choose how many
rows. It writes a local JSONL and everything after that treats it as what it is:
a file on your machine. This is the one outbound request the app makes, and only
when you ask for it by name.

**The preview is read-only.** It shows the first rows, so an editor here could
only ever reach the first rows, and saving that as the training set would look
like cleaning a dataset while touching an arbitrary slice of one. That is the
shape of mistake the rest of this tool exists to catch, so the editor was
removed in v0.17.0. Fixing rows is a job for whatever produced the file; the
battery is what judges all of it.

**The real checks.** mdt's own dataset checks are the cheap ones: rows, columns,
parse errors, class balance. The hundred-check battery is
[dinostomp](https://github.com/collapseindex/dinostomp)'s job and mdt does not
reimplement any of it. It is an **optional import**: present, the button runs it
and shows duplicates, leakage, conflicting keys and the rest; absent, the page
says the battery did not run. It never reads as a pass.

dinostomp is **not on PyPI**, so install it from a checkout:

```bash
pip install -e path/to/dinostomp
```

One trap worth knowing: an editable install keeps reporting whatever version it
was installed at, so `importlib.metadata` can be several versions stale. mdt
reads the version out of the source tree instead.

**What the server promises**, stated precisely because "no network calls" was
the old wording and an app cannot keep it:

- it binds to `127.0.0.1` and nothing else,
- it makes no outbound request unless you ask it to fetch a public dataset,
- it depends on nothing beyond PyYAML, and
- **nothing is uploaded**: a dataset is a path on your machine, read in place.

A test asserts that every page contains no `http://`, no `https://` and no
reference to a CDN, because that promise is the kind that breaks quietly.

Stage 2 writes a plain `mdt.yaml`, so the app and the command line are the same
tool. Anything you can do in the browser you can do by editing the file, and
`mdt gate` and `mdt run` behave identically either way.

## The dashboard

```bash
mdt run                       # writes and refreshes it as the run goes
mdt dash <receipt.json>       # rebuild it later from a receipt
```

One HTML file with the run baked into it, and it is meant to be enjoyable to
leave open.

**The moon is the progress bar.** A pixel moon waxes from new to full as the run
completes, drawn one square at a time in SVG, with the real terminator of a
waxing moon rather than a bar sliding across a circle. It sits in a starfield
that twinkles, it breathes while the run is live, and it is the one number you
can read from across the room. Everything is CSS keyframes and generated SVG:
no script, no library, no network, still one file.

Under it: the loss curve, every check by phase, the attempt timeline if it
restarted, steps against target, wall time, and cost against budget. While a run
is going the page rewrites itself on your configured cadence and carries a
matching refresh header, so an open browser tab is a live view.
`prefers-reduced-motion` turns all of it off.

The curve draws **dashed rules at every restart and checkpoint**, because a loss
jump at a restart boundary is the signature of optimizer, scheduler or RNG state
not coming back, and it is invisible when the attempts table is below the chart.
Long runs are decimated by keeping the minimum, maximum and last value per
bucket with the envelope shaded, so a spike survives decimation instead of being
sampled away. Log scale when the values span more than a decade. Point tooltips
are SVG `<title>` elements, which the browser renders natively with no script.

No server, no CDN, no build step, no dependencies. This tool promises that
nothing leaves your machine, and a script tag pointing at a CDN would quietly
break that promise, so the chart is drawn by hand and the data is inlined. The
test asserts the file contains no `http://`, no `https://` and no `<script>`.
It works offline, it works from `file://`, and it is one file you can keep or
send to someone.

## What it is

`mdt` checks the job before the accelerators get it:

```
   plan  ──▶  canary  ──▶  checkpoint  ──▶  economics  ──▶  receipt
    │           │             │               │               │
  data,      real command,  write, exit,    projected      fingerprints of
  config,    N steps,       relaunch from   hours and $    data, config, code,
  machine    telemetry      it, resume      vs. limits     env; drift invalidates
```

`mdt run` continues the same line past launch:

```
   gate  ──▶  launch  ──▶  watch  ──▶  resume  ──▶  stop  ──▶  receipt
    │           │            │           │           │          │
  the 30     fresh        telemetry,   from the    at your    verdict,
  checks     process,     not stdout   last        hours or   dashboard,
  above      protocol                  checkpoint  dollars    fingerprints
```

One invariant runs under all of it: **nothing is verified because the trainer
said so.** The checkpoint is proven by restoring it in a fresh process. The
loss is read from telemetry the trainer emitted, not from a log it printed. The
receipt binds the verdict to hashes, and `mdt verify` recomputes them.

Thirty checks, each negative-tested to prove it fires, each reporting PASS,
WARN, FAIL, n/a, or UNAVAILABLE. Silence is never a pass; cost is **NOT
ESTIMATED** unless you gave a rate.

| phase | what goes wrong there |
|---|---|
| **your data** | val rows inside train, exact duplicates, blank and unlabeled rows, a class at 2%, rows past `max_seq_len` |
| **your config** | a checkpoint cadence longer than the run, no evaluation, a negative learning rate |
| **your machine** | an output dir you cannot write, no GPU when one is required, a model pinned to `main` |
| **your canary** | NaN, collapse to zero, a 250x explosion that stays finite, a trainer that stalls, crashes, or says nothing |
| **your checkpoint** | written but empty; restorable but resuming at the wrong step; corrupted on disk |
| **your budget** | projected hours or dollars past the limit you declared; a limit declared with no rate |
| **this tool** | see the D series: it has already been wrong six times, in writing |

## Install

```bash
pip install -e .            # from a checkout; PyYAML is the only dependency
pip install -e ".[hf]"      # plus torch and transformers for the Hugging Face adapter
```

Python 3.10+. No network calls, ever. Nothing leaves the machine.

## Quick start

```bash
python examples/make_data.py         # small synthetic dataset
mdt gate -c examples/mdt.yaml        # gate the toy job, about 5 s
mdt gate -c examples/mdt_hf.yaml     # gate a real Trainer job, about 40 s, CPU, no downloads
mdt run  -c examples/mdt_trainer.yaml # gate and run 400 steps of a trainer, about 5 s, then open the dashboard
mdt verify examples/runs/toy/mdt/<stamp>_receipt_mdt_xxxxxx.json
```

What it prints (trimmed):

```
moons-dont-talk v0.1.0
[plan]
  PASS  data-train-val-overlap       train/val overlap: 0.00% (0 of 60 distinct val rows; limit 0.0%)
  PASS  config-checkpoint-cadence    10 checkpoints over the run (every 200 steps)
  n/a   env-gpu-visible              no GPU visible (not required; CPU job)
[canary]
  PASS  canary-finite-loss           all 20 losses finite (first 0.6931, last 0.5965)
  PASS  canary-loss-collapse         loss stayed above 1e-04 (min 0.5965)
  PASS  canary-loss-divergence       loss peaked at 1.0x its opening level (limit 10x)
  UNAV  canary-memory                trainer did not report peak memory
[checkpoint]
  PASS  checkpoint-write             checkpoint at step 20 (1,490 bytes)
  PASS  checkpoint-restore           fresh process restored from the step-20 checkpoint
  PASS  checkpoint-resume            resumed at step 21 and reached step 25
[economics]
  PASS  econ-cost                    projected $0.00 (0.00 h x $2.5/h x 1 device(s))
coverage: 30 checks, 26 applicable: 26 pass, 0 warn, 0 fail; 3 n/a, 1 unavailable
receipt: mdt_8261c5 -> .../runs/toy/mdt/20260824_072204_receipt_mdt_8261c5.json
verdict: PASS: cleared to launch.
```

Edit one number in the config and verify again:

```
receipt mdt_8261c5: INVALID
  - config changed: requirements.max_hours: 2 -> 3
the verdict no longer applies. Re-run the gate.
```

## Commands

| command | what it does | exit code |
|---|---|---|
| `mdt init [path]` | write a starter `mdt.yaml` | 0; 2 if it exists |
| `mdt plan` | static checks only: data, config, environment | 0 pass/warn, 1 fail |
| `mdt gate` | plan + canary + checkpoint proof + economics + receipt | 0 pass/warn, 1 fail |
| `mdt canary` | alias for `gate`; the canary is the gate | same |
| `mdt run` | gate, then run the whole thing: resume on crash, stop on budget, dashboard, receipt | 0 finished, 1 did not |
| `mdt dash <receipt>` | rebuild the HTML dashboard from a receipt | 0; 2 if the receipt is unreadable |
| `mdt ui` | the five stages in a browser, on 127.0.0.1 | 0 |
| `mdt import <config>` | bring in a config somebody else wrote; it will need approval | 0; 2 if it will not load |
| `mdt approve` | record that you read an imported config and agree to it | 0 approved, 1 declined |
| `mdt verify <receipt>` | re-check a receipt against current data, config, code, environment | 0 VALID, 1 STALE, 2 INVALID or TAMPERED |

All take `-c/--config` and `--json`. `gate` also takes `--no-canary` and
`--no-receipt`; `run` takes `--no-gate` and `--no-dashboard`. Outputs land in `<output_dir>/mdt/` with timestamped names
(`YYYYMMDD_HHMMSS_receipt_mdt_xxxxxx.json`, `..._canary_a.jsonl`,
`..._canary_b.jsonl`). If the output dir cannot be created they go to `.mdt/`
beside the config, so the FAIL still has a receipt.

## Wiring a trainer: the protocol

`mdt` never guesses what a trainer is doing. It sets five variables before
launching `train.command`:

| variable | meaning |
|---|---|
| `MDT_TELEMETRY` | JSONL file to append events to |
| `MDT_MAX_STEPS` | stop after this absolute step |
| `MDT_CHECKPOINT_DIR` | where to write checkpoints |
| `MDT_CHECKPOINT_EVERY` | checkpoint every N steps (`0` = never) |
| `MDT_RESUME_FROM` | checkpoint to restore before training (empty = fresh) |

and the trainer appends one JSON object per line:

```json
{"event": "start", "step": 0, "resumed_from_step": null}
{"event": "step", "step": 1, "loss": 0.69, "step_time_s": 0.41, "loader_wait_s": 0.02, "mem_peak_mb": 11820, "loss_resolution": 0.0001}
{"event": "checkpoint", "step": 10, "path": "runs/x/mdt/canary/ckpt/step-10"}
{"event": "end", "status": "ok", "message": null}
```

`TrainerDirectives.from_env()` and `TelemetryWriter` in
[protocol.py](src/moons_dont_talk/protocol.py) make it ten lines. The complete
reference implementation is the pure-Python
[toy trainer](src/moons_dont_talk/adapters/toy_trainer.py), which is also why
the whole planted-defect corpus runs on CPU in about a minute.

**Hugging Face `Trainer`**, live-tested on CPU, a T4, and an A10G
([examples/hf_train.py](examples/hf_train.py)):

```python
from moons_dont_talk.adapters.hf import apply_directives, MDTCallback

args = TrainingArguments(...)
resume = apply_directives(args)                 # honors MDT_* when mdt is driving; no-op otherwise
trainer = Trainer(..., args=args, callbacks=[MDTCallback()])
trainer.train(resume_from_checkpoint=resume)
```

## On a rented GPU

The gate runs unchanged inside a Modal container
([examples/modal_gate.py](examples/modal_gate.py)); run it from the repo root:

```bash
modal profile activate <profile>
modal run examples/modal_gate.py                                  # tiny random GPT-2 on a T4
modal run examples/modal_gate.py --model EleutherAI/pythia-160m --gpu A10G
```

`env-gpu-visible` and `canary-memory` report real numbers there and the
receipt is saved back to `examples/runs/modal/`. What leaves your machine: the
package, `examples/`, and the generated synthetic data. This is opt-in by
construction; `mdt` itself never talks to the network.

## Capabilities: what a trainer can opt into

Five methods are the contract: `setup`, `batches`, `train_step`, `save`, `load`.
Everything after them is a **capability**. Implement one and mdt can measure
something more; leave it out and mdt reports what it could not do rather than
assuming an answer.

| method | what it buys | without it |
|---|---|---|
| `evaluate` | metrics during the run, on the dashboard and in the receipt | no metrics; the loss curve stands alone |
| `probe_step` | `memory-micro-batch`: does this batch size actually fit | UNAVAILABLE, naming the method |
| `teardown` | a place to close files and free a device | nothing happens |

### `probe_step`: does this batch size fit

`per_device_batch_size` is the number most likely to end a run, and the way it
ends one is at hour six on a batch longer than the ones before it. Arithmetic
cannot answer it, because activation memory depends on the model, the sequence
lengths, the attention implementation, the optimizer state and whatever the
framework cached. So the full gate runs your trainer at that size and reads the
number off the device.

```python
def probe_step(self, ctx, micro_batch):
    batch = self.worst_case_batch(micro_batch)   # the longest, not the average
    loss = self.forward_backward(batch)
    return {"mem_peak_mb": torch.cuda.max_memory_allocated() / 1e6,
            "mem_total_mb": torch.cuda.get_device_properties(0).total_memory / 1e6}
```

Build the **worst case you expect**. A size that fits on a median batch and dies
on the longest one has not been proven to fit, and the run that finds out is the
expensive one. Let an out-of-memory error propagate rather than catching it: mdt
tells "this size does not fit" from "this trainer is broken" by looking at what
came out, and a swallowed OOM reads as the second.

`mem_total_mb` is what makes headroom a number instead of a feeling. Report only
the peak and the check says the size ran and the margin was not judged, which is
UNAVAILABLE rather than PASS.

The search starts at your configured size, because the useful answer most of the
time is "yes, with this much room". If that does not hold it bisects downward
within `probe.max_probes`, and each probe is a separate process, because an
out-of-memory error is not something you recover from inside the process that
hit it.

```yaml
probe:
  micro_batch: true       # search, via Trainer.probe_step
  min_headroom_pct: 10    # free device memory a size has to leave
  max_probes: 6           # every probe launches the trainer, so this is a budget
```

What the check says:

| | |
|---|---|
| fits, enough free | **PASS** `micro-batch 4 fits: 9,000 MB peak, 62% free (the floor is 10%)` |
| fits, thin margin | **WARN** `fits with 8% free, under the 10% floor. 5 left enough room.` |
| does not fit | **FAIL** `micro-batch 8 ran out of memory. 5 is the largest that did` |
| no `probe_step` | **UNAVAILABLE** `whether 8 fits is unknown rather than fine` |
| probe raised something else | **UNAVAILABLE** `failed for a reason that is not memory` |
| no device total reported | **UNAVAILABLE** `ran and used 9,000 MB, but the margin was not judged` |

Probing launches the trainer, so it belongs to `mdt gate --full` and never to
the quick pass, which promises to touch no accelerator and keeps it.


## Checks

| check | phase | fires when |
|---|---|---|
| data-train-present | plan | train split missing, unreadable, or empty |
| data-val-present | plan | val configured but missing or empty |
| data-malformed-rows | plan | blank, invalid, empty-text, or unlabeled rows above `max_malformed_pct` |
| data-duplicates | plan | exact duplicates above `max_duplicate_pct` |
| data-train-val-overlap | plan | val rows present in train above `max_train_val_overlap_pct` |
| data-label-balance | plan | WARN when the smallest class is below `min_class_share_pct` |
| data-seq-length | plan | rows over `max_seq_len` (approximate tokens; the finding says so) |
| config-max-steps | plan | non-positive; UNAVAILABLE if unset |
| memory-micro-batch | memory | `per_device_batch_size` does not fit, or leaves less than `probe.min_headroom_pct` free; UNAVAILABLE without `Trainer.probe_step` |
| env-target | plan | UNAVAILABLE when the run is declared for another machine, so the machine checks measured the wrong one |
| env-device-count | plan | `train.num_devices` disagrees with the GPUs visible; FAIL when the target is local, UNAVAILABLE when it is not |
| config-effective-batch | plan | non-positive factors; reports the effective batch |
| config-checkpoint-cadence | plan | no checkpoint would ever be written |
| config-eval-cadence | plan | WARN when no evaluation would run |
| config-learning-rate | plan | non-positive; WARN above `max_learning_rate_warn` |
| env-output-dir-writable | plan | output dir cannot be created or written |
| env-disk-free | plan | free space under `min_free_disk_gb`; UNAVAILABLE above 1 PB reported ([D-004](FINDINGS.md#d-004)) |
| env-gpu-visible | plan | FAIL only with `require_gpu`; otherwise n/a or UNAVAILABLE |
| env-model-revision-pinned | plan | WARN on floating refs; FAIL with `require_pinned_revision` |
| canary-exit | canary | non-zero exit, timeout, or error end event |
| canary-telemetry | canary | no step events: the trainer does not speak the protocol |
| canary-progress | canary | fewer steps than the canary target |
| canary-finite-loss | canary | any NaN or inf loss |
| canary-loss-collapse | canary | WARN when loss reaches the collapse floor, 1e-4 or the trainer's reported resolution ([D-001](FINDINGS.md#d-001), [D-005](FINDINGS.md#d-005)) |
| canary-loss-divergence | canary | FAIL when loss rises past `max_loss_blowup_factor` (10x) its opening level ([D-006](FINDINGS.md#d-006)) |
| canary-loss-trend | canary | WARN when loss did not fall across the canary |
| canary-step-time | canary | WARN when step-time CV exceeds `step_time_cv_warn`; n/a below 50 ms/step |
| canary-loader-wait | canary | WARN when data loading exceeds `loader_wait_warn_share` of step time |
| canary-memory | canary | reports peak memory; UNAVAILABLE if the trainer has none |
| checkpoint-write | checkpoint | no checkpoint event, missing file, or empty file |
| checkpoint-restore | checkpoint | fresh process could not restore, or did not say it did |
| checkpoint-resume | checkpoint | first step after restore is not checkpoint step + 1 |
| econ-runtime | economics | projection exceeds `max_hours` |
| econ-cost | economics | projection exceeds `max_cost_usd`; FAIL if a limit is declared with no rate |

Every threshold lives in one place, [config.py](src/moons_dont_talk/config.py),
and `mdt init` writes a commented template covering all of them.

## Receipts

A receipt is JSON: the verdict, every finding, coverage, the canary summary,
the economics projection, a snapshot of the config, and fingerprints: SHA-256
of each data file, a canonical hash of the config, git HEAD plus a hash of the
dirty diff (or the script hash without git), and a hash of the installed Python
distributions. The receipt's own hash is its id.

`mdt verify` recomputes everything:

| status | meaning |
|---|---|
| **VALID** | nothing bound has changed |
| **STALE** | only the Python environment changed |
| **INVALID** | data, config, or code changed; config drift is reported field by field |
| **TAMPERED** | the receipt body no longer matches its hash |

## Before you trust it

**The corpus is self-planted.** `python -m pytest` runs
[tests/corpus.py](tests/corpus.py): 22 jobs with exactly one thing wrong each,
plus a clean control, and reports **defect recall** (22 of 22) and **false
blocks** (0 of 1) as separate numbers, because "we catch everything" and "we
block nothing good" are different claims. Those defects were planted by the
same hands that wrote the checks, so recall says nothing about failures nobody
here imagined. The live tests are the counterweight: four of the six D entries
came from running the gate on ground it was not written for.

**From `mdt run` on, the step loop is mine.** The gate's whole claim is that
it does not take the trainer's word for anything, and the loop is about a
hundred lines in `adapters/trainer_entry.py` that now sit inside your run. It
is covered by the same planted-defect corpus as the checks and it is driven
in a subprocess so checkpoint restore is still proven in a fresh process, but
a bug there is a bug in your training, and it goes in FINDINGS.md as a D
entry like everything else. If you would rather mdt never touched your loop,
`mdt gate` is unchanged and still the whole tool.

**A canary is a canary.** Twenty steps say the trainer starts, checkpoints,
restores, and does not explode. They do not say it converges, and a run that
fails at step 40,000 passes every check here. Timing and cost projections are
only meaningful on the hardware that will run the job.

**Approximations are labeled.** Sequence length is words times 1.3 until a
tokenizer is wired in. Peak memory and loader wait are whatever the trainer
reports, and the finding says UNAVAILABLE when it reports nothing. Multi-device
jobs are **not tested**.

**Environment variables pass through to your trainer unchanged** (it may need
its own tokens) and are never written to telemetry or receipts. Receipts hold
paths, hashes, and config values; treat them like logs.

## Docs

- **[docs/RESPEC.md](docs/RESPEC.md)**: where this is going. The app becomes the record of a
  model rather than the wizard that configures one, and agents bring it the work
- **[FINDINGS.md](FINDINGS.md)**: what it found, in real training runs and in itself; permanent ids, nothing deleted
- **[CHANGELOG.md](CHANGELOG.md)**: every release
- **[examples/](examples/)**: the toy job, the trainer job, the live `Trainer` job, the Modal GPU job
- **[src/moons_dont_talk/trainer.py](src/moons_dont_talk/trainer.py)**: the four methods you write, in one docstring
- **[src/moons_dont_talk/protocol.py](src/moons_dont_talk/protocol.py)**: the whole trainer contract in one docstring

## Lineage

Sibling of [dinostomp](https://github.com/collapseindex/dinostomp) (dataset
and eval validity). Same method: negative-tested checks, honest coverage, a
public ledger of the tool's own defects. Different cargo: dinostomp inspects
what goes on the pallet, moons-dont-talk inspects the truck before it leaves.

## Third-party

The dashboard embeds the [Fredoka](https://github.com/hafontia/Fredoka)
typeface (SIL Open Font License 1.1), subsetted to about 20 KB of WOFF2 and
inlined as base64, because a link to a font CDN would break the promise that
opening the page makes no network request. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Citing, contributing, license

`CITATION.cff` carries the citation metadata; when citing a result, quote the
receipt id with the version. The entry fee for a new check is a planted defect
in the corpus that proves it fires, plus the clean control still passing.
[Apache-2.0](LICENSE).

<sub>Built by one person, unfunded. If it caught something before your GPUs
did, a bug report is worth more than money and is always free.</sub>
