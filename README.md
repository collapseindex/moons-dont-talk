<!-- pixel-banner:start -->
![moons dont talk: a floating pixel moon with twinkling stars.](data/exports/readme/20260907_171230_readme-banner_pixel-moon_1200x360_s42.gif)

[View the still banner](data/exports/readme/20260907_171230_readme-banner_pixel-moon_1200x360_s42.png)
<!-- pixel-banner:end -->

# 🌙 moons-dont-talk

**Moons don't talk. Receipts do.**

<sub>v0.22.0 · Apache-2.0 · [what it found](FINDINGS.md) · [changelog](CHANGELOG.md) · [citation](CITATION.cff)</sub>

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

**Nothing is set up here.** An agent writes `mdt.yaml` and runs `mdt data`,
`mdt gate` and `mdt run` in a terminal; this is opened when there is something
to watch or something to look back at. There is no wizard, no form and no drop
box. See [AGENTS.md](AGENTS.md).

The browser does two things and nothing else:

| | |
|---|---|
| **Run** | a ticker (elapsed, cost, step, loss, gradient, checkpoints), the moon, the graphs, and a terminal that mirrors the steps as they go by with the supervisor's decisions cut into them. It follows a run started in a terminal; the only control is **Stop**. |
| **Models** | every run this workspace has done, read back off its receipts, grouped into families, with a diff between any two. The checks, the receipt and **Verify** live here, because they are about a run that is over. |

Plus a **Guide**, and a footer with Privacy, License and Terms.

### The run page

```
 ELAPSED     COST      STEP        LOSS      GRADIENT   CHECKPOINTS
 24m 11s     $1.68     2,510/4,000 0.3412    1.24       8

 [ moon ]    loss ────────╲____              gradient ──────────

 step 2,508/4,000  epoch 2:118  loss 0.3441  grad_norm 1.19  2.1 it/s
 step 2,509/4,000  epoch 2:119  loss 0.3427  grad_norm 1.22  2.1 it/s
 [mdt] Checkpoint written at step 2,510
 step 2,510/4,000  epoch 2:120  loss 0.3412  grad_norm 1.24  2.1 it/s

 [ Stop the run ]
```

Six numbers, the moon, the graphs, and a terminal. **The terminal carries the
supervisor's decisions cut into the step stream**, in order, the way a shell
shows them, so a restart appears between the steps it happened between rather
than in a second panel you have to join up by timestamp.

**It follows a run it did not start.** `mdt run` goes in your terminal; the page
tails the telemetry the trainer is writing and the decisions the supervisor is
writing beside it. The one control is **Stop**, which leaves a file where the
supervisor already looks, because a browser cannot signal a process it never
launched.

**The moon goes red when the run leaves its envelope**, and says which threshold
it crossed and by how much: a loss that stopped being a number, a loss above its
own minimum by more than `requirements.max_loss_blowup_factor`, or a gradient
norm well past its own recent median. Those are numbers already in the config, so
the moon measures rather than senses. A moon that changed colour on a feeling
would be a mood ring.

Everything about a run that is **over** lives in Models: the checks, the receipt,
the fingerprints, the checkpoints and the button that re-derives all of it. The
run page is for the run that is happening.

**A config an agent wrote is inert until a person approves it.** The run page
becomes a review screen marked `NEEDS REVIEW`, standing in front of the button it
protects, showing who wrote it and the numbers worth a second pair of eyes.

**Setting a job up is not in the browser.** There is no wizard, no form and no
drop box: an agent writes `mdt.yaml`, runs `mdt data` and `mdt gate` in a
terminal, and opens this when there is something to watch. That is what
[AGENTS.md](AGENTS.md) is for. The app was a five-stage wizard, then four record
categories, and is now the two things a browser is actually for.

The URLs it used to have (`/dataset`, `/data`, `/setup`, `/plan`, `/preflight`,
`/training`, `/after`, `/result`) all land on `/run`, so a saved link still
works.

**The moon goes red when the run leaves its envelope.** Not on a feeling: a loss
that stops being a number, a loss above its own minimum by more than
`requirements.max_loss_blowup_factor`, or a gradient norm well past its own
recent median. It says which one and by how much, because a moon that changes
colour without a reason is a mood ring.

**A config an agent wrote is inert until a person approves it.** Run becomes the
review screen, marked `NEEDS REVIEW`, standing in front of the Start button
rather than a page away from it.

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
mdt ui            # the run page is now a review screen: what runs, on what, for how long, at what cost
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

### Looking at a dataset

In the terminal, where the agent works:

```bash
mdt data data/train.jsonl                 # rows, columns, class balance, the checks
mdt data data/train.jsonl --battery       # and the full dinostomp battery
mdt data --hf stanfordnlp/imdb --split test -n 500 --out data/imdb.jsonl
```

**mdt's own dataset checks are the cheap ones**: rows, columns, parse errors,
class balance. The hundred-check battery is [dinostomp](https://github.com/collapseindex/dinostomp),
a separate tool with its own corpus of planted defects. Installed, `--battery`
runs it and shows duplicates, leakage, conflicting keys and the rest. Absent, the
check reports UNAVAILABLE and names what would enable it. It never reads as a
pass.

dinostomp is **not on PyPI**, so install it from a checkout:

```bash
pip install -e path/to/dinostomp
```

One trap worth knowing: an editable install keeps reporting whatever version it
was installed at, so `importlib.metadata` can be several versions stale. mdt
reads the version out of the source tree instead.

**`--hf` is the only thing in this project that talks to the internet.** It is a
command you type, naming the dataset you want. It writes a local JSONL and
everything after that treats it as what it is: a file on your machine.

### What the app promises

Stated precisely, because "no network calls" is the kind of promise that breaks
quietly:

- `mdt ui` binds to `127.0.0.1` and nothing else,
- **the served app has no code that can reach the network at all** (the Hugging
  Face fetch lives in `mdt data`, not here),
- no page carries an external stylesheet, script, font or image; the typeface is
  embedded in the page,
- the only thing it writes is the one-line file that asks a run to stop, and
- it depends on nothing beyond PyYAML.

Two tests hold that: one asserts no page contains `http://`, `https://` or a CDN
reference, and one asserts nothing the server imports can open a connection.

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
python examples/make_data.py          # small synthetic dataset
mdt data examples/data/train.jsonl    # rows, columns, class balance, the checks
mdt gate -c examples/mdt.yaml         # gate the toy job, about 5 s
mdt gate -c examples/mdt_hf.yaml      # gate a real Trainer job, about 40 s, CPU, no downloads
mdt run  -c examples/mdt_trainer.yaml # gate and run 400 steps of a trainer, about 5 s
mdt ui                                # watch it, in another terminal, while it runs
mdt verify examples/runs/toy/mdt/<stamp>_receipt_mdt_xxxxxx.json
```

`mdt run` and `mdt ui` are meant to be two terminals: the run goes in one, and
the page in the other follows it. The page does not start runs.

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
| `mdt data <file>` | rows, columns, class balance, the checks; `--battery` for dinostomp, `--hf` to fetch one | 0 pass, 1 fail |
| `mdt ui` | the run and the model library in a browser, on 127.0.0.1 | 0 |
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

- **[AGENTS.md](AGENTS.md)**: how a coding agent drives this. The loop, the exit
  codes, why UNAVAILABLE is not a pass, the config keys that are wrong twice over,
  and what never to do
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
