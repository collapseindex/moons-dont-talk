# Findings

A ledger, not an essay. Every entry has an id, a subject, the check or module
it concerns, a date, a status, and enough of the record to re-derive it.

Three series, because they are different kinds of claim and averaging them
would be the first dishonest thing in this file:

| series | what it records |
|---|---|
| **D** | a defect in moons-dont-talk itself: a check that passed on something it had not verified, or crashed instead of judging |
| **O** | an observation about real training runs, made while testing the gate on live trainers and rented GPUs |
| **N** | a negative result: something that held everywhere it was tried, recorded so the absence of a finding is itself on record |

Ids are permanent. A withdrawn entry keeps its id and gains a `WITHDRAWN`
status with the evidence that killed it. Sixteen of the first nineteen entries
are against this tool, which is the number to read first.

**Reproducing anything here** needs no API key and no spend unless the entry
says otherwise:

```bash
python -m pytest                                 # the planted-defect corpus, CPU, about a minute
python examples/make_data.py
mdt gate -c examples/mdt_hf.yaml                  # the live Trainer job, CPU, about 40 s
modal run examples/modal_gate.py --gpu A10G --model EleutherAI/pythia-160m   # spends cents
```

## Index

| id | subject | finding | status |
|---|---|---|---|
| [D-001](#d-001) | `canary-loss-collapse` | a loss pinned at zero had no check of its own | fixed |
| [D-002](#d-002) | config loader | `1.0e9` arrived as a string and a check crashed | fixed |
| [D-003](#d-003) | HF adapter | losses reported one step late | fixed |
| [D-004](#d-004) | `env-disk-free` | passed on 8 exabytes of free space | fixed |
| [D-005](#d-005) | `canary-loss-collapse` | floor finer than the trainer can report | fixed |
| [D-006](#d-006) | `canary-loss-divergence` | a 250x finite explosion only earned a WARN | fixed |
| [O-001](#o-001) | AdamW + gradient clipping | an absurd learning rate saturates instead of producing NaN | confirmed |
| [O-002](#o-002) | pythia, lr 5e-4 full fine-tune | 160m saturates to 0.0 on an A10G, 410m diverges to 2,211 on CPU | confirmed |
| [N-001](#n-001) | checkpoint restore proof | held on every substrate tried, up to a 977 MB checkpoint on an A10G | recorded |

## Defects in moons-dont-talk

### D-001
**A loss pinned at zero had no check of its own**
`canary-loss-collapse` · 2026-08-24 · fixed

The first live test against a real Hugging Face `Trainer` (tiny random GPT-2,
CPU) planted a learning rate of 1e9 expecting `canary-finite-loss` to fire. It
did not ([O-001](#o-001)): the loss went from 5.30 to exactly 0.0000 within 12
steps and the gate cleared the run with a single WARN on the config.

"NaN detection" is not "bad learning-rate detection." A loss at zero a dozen
steps from random init is saturation or leakage, never learning, and the gate
had no name for it.

Added `canary-loss-collapse` (WARN when a reported loss is at or below the
collapse floor during the canary), a `zero_loss` fault in the toy trainer, and
the corpus case `loss_collapse_to_zero`. The HF example remains the live
reproduction: set `--lr 1e9` and the gate WARNs twice instead of once.

### D-002
**`1.0e9` arrived as a string and a check crashed**
config loader · 2026-08-24 · fixed

The same live test crashed inside `config-learning-rate` with `'<=' not
supported between 'str' and 'int'`. YAML 1.1 (PyYAML) parses an exponent as a
float only when the exponent carries a sign (`1.0e+9`); `1.0e9` is a string.

A config value the loader did not validate reached a check and took the whole
gate down with a traceback, which is the one thing a gate must never do: a
crash is neither PASS nor FAIL.

The loader now coerces numeric fields from strings and raises a `ConfigError`
naming the field when it cannot (`train.learning_rate must be a number, got
'fast'`). Covered by `tests/test_config.py`.

### D-003
**Losses reported one step late**
HF adapter · 2026-08-24 · fixed

The first live run printed "12 step events received" and "all 11 losses
finite". The adapter emitted the step event in `on_step_end`, before `Trainer`
logged that step's loss in `on_log`, so every loss was attached to the
following step and the first was empty.

The adapter holds each step until its `on_log` arrives and flushes it without a
loss only if the next step comes first. 12 of 12 losses now line up with their
steps.

### D-004
**Passed on 8 exabytes of free space**
`env-disk-free` · 2026-08-24 · fixed

The first gate on a rented GPU (Modal, T4) printed:

```
  PASS  env-disk-free   8589934592.0 GB free at /root/mdt/examples/runs/modal (minimum 1.0 GB)
```

The container's overlay filesystem reports a number no disk has, and the check
compared it to the minimum and passed it. A check that passes on nonsense is
worse than one that says it cannot see: in a container the real limit is the
volume or the ephemeral quota, neither of which `shutil.disk_usage` on an
overlay reports. The gate had verified nothing and said PASS.

`env-disk-free` now reports UNAVAILABLE when the reported free space exceeds
1 PB (`DISK_FREE_PLAUSIBLE_MAX_GB`), naming the probe path and the implausible
number. `tests/test_env.py` uses the exact figure Modal returned. The next
Modal run printed:

```
  UNAVAILABLE env-disk-free   filesystem at /root/mdt/examples/runs/modal reports 8,589,934,592 GB free, which is not a real disk (container overlay?); free space not verified
```

### D-005
**Floor finer than the trainer can report**
`canary-loss-collapse` · 2026-08-24 · fixed

The first real-model run (pythia-160m, A10G, lr 5e-4, 240 synthetic rows)
tripped `canary-loss-collapse`: 8.78 to 0.0000 by the third step. Everything
else passed, including a 977 MB checkpoint written on the GPU and restored in
a fresh process.

HF `Trainer` logs `loss` rounded to four decimals, so "0.0000" means "below
5e-5", and the check's 1e-6 floor was asking a question the source could not
answer. Whether the run was memorization or damage was open until
[O-002](#o-002) settled it: damage. The WARN was correct.

The floor is now 1e-4, and the protocol gained an optional `loss_resolution`
field: an adapter that can only report coarse losses says so, and the collapse
floor rises to match. The HF adapter reports 1e-4.

### D-006
**A 250x finite explosion only earned a WARN**
`canary-loss-divergence` · 2026-08-24 · fixed

The [O-002](#o-002) reproduction (pythia-410m, lr 5e-4, CPU) diverged while
staying finite: loss 8.6 to 2,211 in three steps, grad norm to 7,908.
`canary-finite-loss` passed (nothing was NaN) and the only check that noticed
was `canary-loss-trend`, a soft WARN meant for "did not improve."

Divergence and non-improvement are different failures with different
remedies, and a gate that files a blown-up run under "maybe noisy" will clear
it. Finite is not the same as fine.

Added `canary-loss-divergence`: FAIL when loss rises past
`requirements.max_loss_blowup_factor` (default 10x) its opening level. A
`diverge` fault in the toy trainer plants it; corpus case
`loss_divergence_finite`.

### D-007
**A receipt written by `mdt run` verified as TAMPERED**
`receipt.build_receipt` / `run` · 2026-09-07 · fixed

The first `mdt run` receipt failed its own `mdt verify` with
`receipt body does not match its hash`. Nobody had edited it. `build_receipt`
hashes the body and stores the digest as the last step, and the run path then
set `receipt["kind"] = "run"` on the returned dict, after the hash was taken.
Every run receipt was born invalid.

The tamper check was right and the tool was wrong, which is the good version
of this failure: the receipt is supposed to be worthless the moment its body
and its digest disagree, and it was. It is also the same shape as every other
D entry here, a step that trusted something it had not verified, this time
trusting that a dict was finished.

`kind` is now a parameter of `build_receipt` and part of the body before the
digest is computed. `tests/test_run.py::test_run_completes_and_writes_a_receipt`
asserts the kind, and `test_receipt.py` covers the round trip.

Found by running `mdt verify` on the first receipt the new command produced,
which was luck: nothing in the suite verified a run receipt yet. It does now.

### D-008
**A resumed run re-trained on the batches it had already done**
`adapters/recipe_entry` / `mdt run` · 2026-09-07 · fixed

A probe recipe recorded every `(epoch, batch)` it trained on and killed itself
at step 12 of a 20-step run that checkpointed every 5 steps. The supervisor
resumed from step 10 and finished. The record:

    distinct (epoch, batch) pairs trained: 12
    epoch 0 batch 0 trained at steps [1, 11]
    epoch 0 batch 1 trained at steps [2, 12]
    ... eight more

Twenty steps covered twelve distinct batches. The resumed process restored the
step counter but started the loop at `epoch = 0`, so `batches()` reshuffled on
`seed + 0` and yielded the same order the first attempt had already trained on.
Half the run was duplicate work, and the model saw those examples twice, which
is not the schedule the config describes.

Nothing reported this. Loss kept falling, the step counter kept rising, the
receipt said PASS. It is the same failure class as the rest of this ledger: a
step that trusted something it had not verified, here trusting that a step
number is enough to describe where a run is.

`mdt` now writes `.mdt_checkpoint.json` into each checkpoint directory carrying
the step, the epoch and the position within the epoch, and a resume restores
all three and skips forward to it. After the fix the same probe covers all
twenty distinct batches. Work between the last checkpoint and the crash is
still redone, which is inherent to checkpointing rather than a defect.

Regression: `tests/test_run.py::test_a_resumed_run_continues_the_order_instead_of_repeating_it`.

Still not restored on resume, and not yet claimed anywhere: RNG state, and any
optimizer or scheduler state the recipe's own `save` does not write. A resume
is therefore close to an uninterrupted run, not identical to one. Documented
rather than implied.

### D-009
**A checkpoint killed halfway through was treated as resumable**
`run.latest_checkpoint_dir` · 2026-09-07 · fixed

`latest_checkpoint_dir` accepted any directory named `step-N` that was not
empty. A process killed while writing a checkpoint leaves exactly that: a
directory with some of the files in it. The supervisor would pick it as the
newest checkpoint and resume from a truncated file, which fails later and in a
place that has nothing to do with the cause.

Reproduced by writing `step-999/state.json` containing `{"value": 0.5` and
asking for the latest checkpoint. It returned step 999.

Completeness is now a marker: `.mdt_checkpoint.json` is written after the
recipe's `save` returns, and a directory without it is not a checkpoint.
`incomplete_checkpoints()` lists the leftovers so they are visible rather than
silently skipped.

Regression: `tests/test_run.py::test_a_half_written_checkpoint_is_not_resumable`.

### D-010
**`mdt run` had no stall timeout**
`run.run_training` · 2026-09-07 · fixed

The canary has `canary.timeout_s`. The supervised run has nothing equivalent:
the poll loop waits on `proc.poll()` forever. A recipe that deadlocks, blocks
on a network filesystem, or wedges a GPU is indistinguishable from a slow one,
and the run burns wall-clock and money until a human notices.

The budget check does eventually stop it when `max_hours` or `max_cost_usd` is
set, which is a backstop rather than a fix, and neither is required. A run with
no budget declared hangs indefinitely.

The remedy was a policy question rather than a code question: what counts as
stalled depends on the step time of the job, and a fixed timeout fires on any
recipe with a long first step.

Fixed by learning the threshold instead of declaring it. The supervisor keeps a
rolling median of the last fifty step intervals and calls the run hung after
`run.stall_factor` times that, never sooner than `run.stall_floor_s`. Before the
first step there is no pace to compare against, so a separate
`run.startup_grace_s` covers "alive but has not started training", which is a
different fault with a different cause and gets a different message.

A hung process is terminated, then killed if it does not go, and counted as a
restartable failure. Regression:
`tests/test_run.py::test_a_hung_recipe_is_killed_instead_of_polled_forever`,
which trains five quick steps and then sleeps for an hour.

Two off-by-one defects surfaced while testing it, both fixed: `max_restarts: 0`
still permitted one restart, and a repeated hang after a resume overwrote the
first hang's message, which was the informative one.

### D-011
**The gate reported an effective batch size the runner did not deliver**
`run._recipe_env` / `config-effective-batch` · 2026-09-07 · fixed

`grad_accum` has been in the config schema since v0.1.0. One check read it, to
print `effective batch = 8 x 4 accum x 1 devices = 32`. Nothing else in the
recipe path ever read it. A job configured for an effective batch of 32 trained
with an effective batch of 8, and the tool printed the 32 in a PASS line.

Worse than a dead field. A dead field does nothing; this one produced a
confident, specific, wrong number, in the phase whose whole job is to tell you
what is about to happen.

The same line had a second defect:

    env[ENV_GROUP] = str(cfg.train.per_device_batch_size or cfg.train.grad_accum or 1)

Batch size and accumulation factor are different quantities with different
units, fused by an `or`. A config that set only `grad_accum: 4` told the recipe
its batch size was 4.

Fixed by delivering what the config declares: `ctx.grad_accum` now reaches the
recipe, separately from `ctx.group`, and the check says plainly that mdt passes
the number and the recipe is what honours it. mdt does not accumulate for you,
because doing it correctly requires the token count of the whole accumulation
window and only the recipe knows how to compute that.

Found by a survey of how other trainers handle accumulation, not by a test,
which is its own small lesson: the corpus only catches defects someone thought
to plant.

**The trap this sits next to**, now documented in `Recipe.train_step`: dividing
each microbatch loss by `grad_accum` is not equivalent to one larger batch when
sequences differ in length, because a mean-reduced loss has already divided by
that microbatch's own token count. Short sequences end up weighted more per
token. This shipped in every major trainer until October 2024
([transformers#34191](https://github.com/huggingface/transformers/pull/34191),
[#34198](https://github.com/huggingface/transformers/pull/34198), released in
v4.46.0). Sum-reduce and divide once by the token count of the whole window.

A check that would have caught it for everyone, and that mdt is the right shape
to run, is recorded as [N-002](#n-002).

### D-012
**Every restart row in every receipt recorded the wrong starting step**
`run.run_training` · 2026-09-07 · fixed

    Attempt(attempt_index, result.steps_done if resume else None, ...)

The second positional argument is `resumed_from_step`, meaning where the
attempt began. `result.steps_done` at that point is where the attempt **ended**.
So an attempt that resumed at step 100 and ran to 200 was recorded as having
resumed from 200, and the dashboard's attempt table printed it.

Small, and exactly the kind of thing this ledger exists for: the receipt is the
product, and it was stating a fact that was not true. Fixed by capturing the
step count before the attempt starts.

### D-013
**A resumed run drew a loss curve that folded back on itself**
`run.RunResult` · 2026-09-07 · fixed

Work between the last checkpoint and a crash is legitimately redone, so those
step numbers appear twice in the telemetry. The result object appended both, so
`losses` held step 11 twice, the "first" and "last" loss in the receipt could
come from different attempts, and the dashboard's SVG polyline ran backwards
along the x axis where the replay overlapped.

`RunResult.curve()` now returns one point per step, later value wins, in step
order. The judge, the receipt and the chart all read it.

### D-014
**A run with a custom checkpoint directory always failed its own checkpoint check**
`run._judge` · 2026-09-07 · fixed

`run-checkpoint-final` re-derived the checkpoint directory from the telemetry
path instead of using the directory the run had just written to. `run.checkpoint_dir`
is a supported config key, so any job that set it got
`FAIL: checkpointing was configured but nothing is on disk` on a healthy run
whose checkpoints were sitting exactly where it asked for them.

The directory is now passed in. Two independent sources of the same fact is one
too many, which is the general form of this defect.

### D-015
**The dashboard's decimation deleted the spikes the tool exists to catch**
`dashboard._downsample` · 2026-09-07 · fixed

Any run over 1,500 steps was reduced with `points[int(i * stride)]`: keep every
Nth point, discard everything between. Whatever happened between two samples
was not drawn. A loss spike is a small number of steps, so on a long run the
one event `canary-loss-divergence` exists to catch was the event most likely to
vanish from the picture of it.

TensorBoard has the same class of problem by reservoir sampling and it is a
known complaint. W&amp;B's default is the fix: bucket the x axis and keep the
minimum, maximum and last value of each bucket, drawing the line through
`last` with the min-max envelope shaded behind it. A spike then survives
decimation as a tall band rather than disappearing.

Now `_buckets()`. Also added, from the same survey: log scale when the values
span more than a decade and none is non-positive, dashed rules on the x axis at
every restart and checkpoint, and `<title>` elements for native browser
tooltips, which need no JavaScript.

The restart rules are the one worth naming. A loss jump at a restart boundary
is the signature of optimizer, scheduler or RNG state failing to come back, and
it was invisible while the attempts table sat below the chart. No major tracker
draws it; the TensorBoard request for reference lines has been open since 2019.

### D-016
**The dashboard refreshed every 10 seconds no matter what the config said**
`dashboard.render` · 2026-09-07 · fixed

`run.dashboard_every_s` controls how often the file is rewritten. The meta
refresh tag inside it was the literal `content="10"`. Set the interval to 60
and the browser reloaded six times per new version; set it to 5 and the page
showed stale numbers most of the time. Two numbers for one fact, and only one
of them was the one the user set.

### D-017
**The full gate could not launch a `Trainer` job at all**
`canary.build_command`, `canary.launch` · 2026-09-07 · fixed

`mdt run` sends a trainer through `adapters.trainer_entry` and hands it the
`MDT_TRAINER` environment. The canary read `train.command` directly. For a job
that declares `trainer:` and no command, that is `None`, which became the
string `"None"` and then the argument to `subprocess.run`.

So on the job shape the `Trainer` API exists to support, `mdt gate --full`
reported:

```
FAIL  canary-exit          trainer exited with code -1. could not launch 'None'
FAIL  canary-telemetry     no step events received: the trainer did not speak the protocol
FAIL  canary-progress      stopped at step 0 of 20
FAIL  checkpoint-write     no checkpoint event during the canary
FAIL  checkpoint-restore   not evaluated: no checkpoint to restore
FAIL  checkpoint-resume    not evaluated: no checkpoint to restore
```

Six failures, none of them about the job. The canary exists to catch a trainer
that does not run, and it could not run a `Trainer`.

Two things hid it. The failure looks exactly like a broken trainer, which is
the canary's normal output, so the message was never suspicious. And no test
ran a full gate against a trainer-only config: `test_negative` drives the
`command:` shape, and every test that uses a `Trainer` goes through
`run_training`, which had its own command builder. Two builders for one
question, and only one of them knew the answer.

Found while wiring the memory probe into the full gate, which is the same
phase.

Fixed by making `build_command` and a new `trainer_env` the single source for
both callers, so the canary launches the thing `mdt run` will launch. The
regression test drives a full gate on a `Trainer` and asserts the canary and
checkpoint checks pass, which is the assertion that did not exist.

## Observations about training runs

### O-001
**An absurd learning rate saturates instead of producing NaN**
AdamW + gradient clipping · tiny random GPT-2, CPU · 2026-08-24 · confirmed

lr = 1e9 with AdamW and `Trainer`'s default `max_grad_norm=1.0` never
overflowed fp32. The weights saturated and the loss went 5.30 to exactly
0.0000 in 12 steps. Adam's update is roughly lr-sized regardless of gradient
magnitude, so an absurd lr moves every weight by an absurd, finite amount;
nothing along that path is NaN. Reproduce with
`examples/mdt_hf.yaml` and `--lr 1e9`. Led to [D-001](#d-001).

### O-002
**pythia at lr 5e-4, full fine-tune: 160m saturates, 410m diverges**
pythia-160m on A10G; pythia-410m on CPU · 2026-08-24 · confirmed

Same 240-row synthetic corpus, same recipe (AdamW, lr 5e-4, batch 8, seq 32,
default clipping). pythia-160m on the A10G: 8.78 to 0.0000 by step 3, receipt
`mdt_2a4bd3`. pythia-410m on CPU at full precision: label masking normal (7 to
11 label tokens per 32-token row), loss

```
8.600280  15.475467  2210.777832  1501.482910
```

held-out val loss after four steps 12,076. The recipe is destructive for
pythia at this learning rate; the 160m zero was saturation ([O-001](#o-001)'s
shape), not memorization. Settled [D-005](#d-005); led to [D-006](#d-006).

## Negative results

### N-002
**A preflight nobody runs: does `bs=b, ga=g` equal `bs=b*g, ga=1`?**
`mdt gate` · 2026-09-07 · proposed, not built

The October 2024 gradient accumulation bug ([D-011](#d-011)) was invisible for
years because nobody ran the one experiment that exposes it: train a handful of
steps at batch `b` with accumulation `g`, train the same steps at batch `b*g`
with accumulation 1, same seed and same data order, and compare the losses.
They should match to numerical tolerance. For every major trainer, they did not.

That experiment is a preflight, it costs a few steps, and it is exactly the
shape of everything else in this tool. Recorded here before it is built so the
idea is dated and the gap is visible.

Not built yet because it needs the recipe to expose an accumulation path, and
mdt currently passes the accumulation factor without owning the loop.

### N-001
**The checkpoint restore proof held on every substrate tried**
`checkpoint-write`, `checkpoint-restore`, `checkpoint-resume` · 2026-08-24 · recorded

Write, exit, relaunch from the checkpoint in a fresh process, confirm the
first step is checkpoint + 1. Held for: the toy trainer (1.5 KB JSON, CPU),
the tiny GPT-2 through HF `Trainer` (1.5 MB, CPU), the same on a T4 (receipt
`mdt_4cccd2`), and pythia-160m on an A10G (977 MB, receipt `mdt_2a4bd3`).
Recorded because a gate whose headline check has never been seen to hold on
real weights is a gate you should not trust yet, and because the day it fails
somewhere this entry is what the failure is measured against.
