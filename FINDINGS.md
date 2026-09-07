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
status with the evidence that killed it. Seven of the first ten entries are
against this tool, which is the number to read first.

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
