# AGENTS.md

You are a coding agent. This file is how you drive **moons-dont-talk** (`mdt`).

The division of work is the whole point:

- **You** talk to the person, find and convert the data, write the config, run
  the checks, and explain what came back.
- **mdt** decides whether the job is viable, proves it, runs it, and returns
  evidence.
- **The browser** shows the run while it happens and remembers it afterwards.
  It is not where the job gets set up. There is no wizard.

Everything below happens in the terminal, in your session, before anybody looks
at a page.

## The loop

```bash
mdt init                      # a starter mdt.yaml, if there is not one
mdt plan   -c mdt.yaml        # static checks: data, config, machine. No GPU.
mdt gate   -c mdt.yaml        # the above, plus real steps and a checkpoint proof
mdt run    -c mdt.yaml        # gate, then the whole thing, with a receipt
mdt ui                        # the live view, and every run you have done
mdt verify runs/.../receipt.json
```

`plan` is cheap and touches no accelerator. `gate` launches the trainer for a
few real steps, proves a checkpoint restores in a fresh process, measures what
fits, and projects the cost. Run `plan` while you are still editing; run `gate`
before you spend anything.

## Read the verdict, then read the UNAVAILABLE lines

Every check reports `PASS`, `WARN`, `FAIL`, `NA` (does not apply to this job) or
`UNAVAILABLE` (applies, and the evidence is missing).

**`UNAVAILABLE` is not a pass.** It is the tool saying it could not answer. When
you summarise a gate for the person, say what could not be checked and why, not
only what passed. A green verdict with four unavailable checks is a different
sentence from a green verdict with none.

```
PASS         env-disk-free        142.3 GB free at runs/exp1 (minimum 5 GB)
UNAVAILABLE  memory-micro-batch   this trainer does not implement probe_step,
                                  so whether 8 fits is unknown rather than fine
UNAVAILABLE  env-target           declared to run on modal; the machine checks
                                  below measured this machine, which is not that one
```

Exit codes: `0` pass, `1` warn, `2` fail, `3` the config or the data could not
be read at all.

## Writing the config

`mdt.yaml`, one job. The keys that matter most:

```yaml
version: 1

train:
  trainer: "my_trainer:Mine"    # module:Class, or use `command:` for a script
  max_steps: 400
  per_device_batch_size: 8
  grad_accum: 1
  num_devices: 1                # multiplies BOTH cost and effective batch
  learning_rate: 2.0e-5
  checkpoint_every: 50
  output_dir: runs/exp1

data:
  train: data/train.jsonl
  val: data/val.jsonl

model:
  name: org/model
  revision: "1da27e6c..."       # pin a commit; "main" is not a pin

environment:
  target: local                 # local | modal | runpod | other
  device: "A100-40GB"           # optional label, recorded, never verified

requirements:
  max_hours: 4
  max_cost_usd: 20
  max_loss_blowup_factor: 5     # what counts as the loss going wrong

economics:
  gpu_hourly_usd: 2.10          # your rate. mdt never looks up a price.

lineage:
  family: card                  # every version of one model shares this
  version: r3
  purpose: probe                # probe | validation | smoke | real | anything
  note: "checking the batch fits before the long one"
  parent: mdt_a1b2c3            # the receipt id this run descends from
```

`purpose` and `note` are yours to fill in and nobody else's: you are the one who
knows whether this is a smoke test or the run that matters. They land on the
receipt and show up beside the run in Models, which is where somebody reads them
three weeks later.

Three of these are worth getting right because they are wrong twice over:

- **`num_devices`** scales the projected cost *and* the effective batch size.
- **`environment.target`** decides whether the machine checks describe the
  machine that will do the work. Declare `modal` and mdt reports its own disk
  and GPU readings as UNAVAILABLE, because they are about a laptop.
- **`lineage`** is declared and never guessed. Leave it out and the run is a
  root, which is true. Fill it in and runs become a tree with diffs.

## Writing a trainer

Five methods. mdt owns the CLI, the step loop, checkpoint cadence, resume,
telemetry, the budget and the receipt.

```python
from moons_dont_talk import Trainer

class Mine(Trainer):
    def setup(self, ctx): ...
    def batches(self, ctx): ...
    def train_step(self, ctx, batch): ...      # return a float, or a dict
    def save(self, ctx, path): ...
    def load(self, ctx, path): ...
```

`train_step` may return `{"loss": 0.31, "grad_norm": 1.2, "lr": 2e-5}`. Anything
in that dict is charted and kept. **Report `grad_norm` if you can**: it is what
the live view watches to say a run has gone unstable.

**Gradient accumulation is yours, and there is a trap in it.** Dividing each
microbatch loss by `grad_accum` is not equivalent to a larger batch when
sequences differ in length. Sum-reduce, divide once by the token count of the
whole window. This shipped in every major trainer until October 2024.

Anything past those five is a **capability**. Implement it and mdt measures
more; leave it out and mdt says what it could not do:

| method | what it buys |
|---|---|
| `evaluate(ctx)` | metrics during the run, charted and in the receipt |
| `probe_step(ctx, micro_batch)` | `memory-micro-batch`: whether the batch size actually fits |
| `teardown(ctx)` | somewhere to close files and free a device |

## When you wrote the config, not the person

A config an agent imported does not run until a person approves it.

```bash
mdt import their.yaml --by "you" --note "merged two sources, dropped 317 off-style"
# ... the person reads it and approves ...
mdt approve -c mdt.yaml --by "alex"
mdt run -c mdt.yaml
```

Approval binds to the exact bytes of the config. Change one number afterwards
and it voids itself and names the field that moved. `mdt run` refuses on an
unapproved import and says so, so do not work around it: surface it.

## On rented compute

mdt runs where you start it. It holds no credentials and launches nothing
remotely. To train on a provider, install mdt in the image and run it there:

```bash
pip install moons-dont-talk
mdt run -c mdt.yaml
```

Set `environment.target` so the gate is honest about which machine it measured.
Run the gate on the target if you want its machine checks to mean anything.

## Showing the person

```bash
mdt ui              # http://127.0.0.1:8765, this machine only
```

Two things live there and nothing else:

- **Run** — the run happening now: the moon, loss, gradient, steps, epochs,
  checkpoints as they land, and every decision the supervisor made with the
  evidence behind it. The moon goes red when the loss or the gradient leaves
  the envelope the config declared.
- **Models** — every run this workspace has done, read back off its receipts,
  grouped into families, with a diff between any two.

Open it when there is something to watch or something to look back at. Do not
send somebody there to configure a job; that is your half.

## What never to do

- **Never present UNAVAILABLE as fine.** Name what could not be checked.
- **Never explain a difference as a cause.** The diff says the data grew by
  2,184 rows and the learning rate halved. Which one mattered is a hypothesis,
  and a hypothesis stated like a measurement is how a record stops being worth
  anything. Say "worth testing" and change one thing.
- **Never call a falling loss a working model.** It means the optimizer worked.
  Held-out evaluation is a different claim.
- **Never edit a receipt.** It is hashed. `mdt verify` re-derives the data,
  config, code and environment and reports which one moved.
- **Never delete a bad run to tidy up.** A run that happened and left no trace
  is the thing this tool exists to prevent.

## Where to read more

- [README.md](README.md) — the whole tool
- [docs/RESPEC.md](docs/RESPEC.md) — why the app is a record and not a wizard
- [FINDINGS.md](FINDINGS.md) — every defect this has found, including its own
- [src/moons_dont_talk/protocol.py](src/moons_dont_talk/protocol.py) — the
  trainer contract, if you are wiring up something that is not a `Trainer`
