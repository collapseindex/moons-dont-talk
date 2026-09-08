# Respec: from wizard to record

**Status:** accepted direction, 2026-09-07. Supersedes the five-stage wizard
framing in the README's app section. Nothing in `mdt gate`, `mdt run`, the
`Trainer` API or the receipt format is being thrown away; this changes what the
app is *for* and what gets built next.

## The one-line change

The app stops being where a person prepares a training run, because by the time
they open it the run is already prepared.

> **Agents run models. moons-dont-talk remembers why they exist.**

A coding agent talks to the human, finds and converts the data, and drives the
job. mdt takes data, intent and constraints, decides whether the run is viable,
proves the configuration, executes it, and returns evidence. The web app is
where you watch that happen and where you go afterwards to find out what
produced a model.

`mdt.yaml` stops being a thing you author. It becomes a thing mdt emits: a
receipt of a decision, not the interface for making one.

## This is not hypothetical. It already happened.

The Moondream card reader (`pottery-wheel`, `engine/TRAINING.md`) was built by
exactly this workflow before the workflow had a name. An agent found and
composed the data, ran the checks, trained three times on rented A100s, and
wrote up the evidence. It is the reference case for everything below, and every
claim in this document should be checked against it.

What that project produced, in mdt's vocabulary:

| | |
|---|---|
| model family | `moondream3.1-9B-A2B+lora` |
| versions | r1 @87, r2 @199, r3 @400 |
| base | Moondream 3.1, revision `1da27e6c2d2f9118de14560df456881dc62d91f3` |
| datasets | one per run, each composed from parts on disk |
| interventions | r2 resumed at 115 after a client disconnect; r3 resumed at 320 after a GPU preemption |
| spend | about $10 of Modal credit for the day, three runs plus evals |

Three observations from it drive this respec.

**1. The runs form a lineage and nothing recorded it.** r1 → r2 → r3 is a model
family. Each version changed the dataset and kept the base. That structure lived
in a person's head and then in a hand-written markdown table.

**2. The most valuable output was a diff, written by hand.** Section 5.5 of that
report, "What each run taught", is five findings and every one of them is a
comparison between two runs:

- per-serving keys appeared on 0 of 10 labels at step 100 and 8 of 10 at step 199
- flower species scored 0.43 at three examples per class and 0.77 at ten
- balancing the label bases moved omission, then fixed it, between step 200 and 400
- receipts plateaued at item count (0.60) across all three runs while totals held at 0.87
- label ECE improved 0.21 → 0.06 → 0.04 without ever being trained for

Producing that table took a person reading six result files. **That is the
feature.** mdt already fingerprints data, config, code and environment on every
receipt, which is four of the five things you need to explain a difference
between two runs. It is missing one field and a screen.

**3. The supervisor's existing behaviour is the product.** Two of three runs died
and resumed from checkpoints. That is `mdt run` working. What it lacked was a
place to say so afterwards in a form better than a log line.

## What mdt owns, and what it does not

The line that matters is the `Trainer` API. Today you write `setup`, `batches`,
`train_step`, `save`, `load`, and mdt drives the loop without knowing what your
model is. That boundary is why the same engine drives a 9B MoE, a 410m pythia
and a counter in a test file.

Probes cross that boundary. Searching microbatch size means running *your*
forward and backward at shapes mdt chose. Selecting a dtype means constructing
*your* model at that dtype. **So probes are optional capabilities, never
requirements.**

```python
class Trainer:
    # required, unchanged
    def setup(self, ctx): ...
    def batches(self, ctx): ...
    def train_step(self, batch, ctx): ...
    def save(self, ctx): ...
    def load(self, ctx): ...

    # optional. Absent means the probe reports UNAVAILABLE, never a guess.
    def probe_step(self, ctx, *, micro_batch, seq_len): ...
    def set_precision(self, ctx, dtype): ...
```

A trainer that implements `probe_step` gets microbatch search. One that does not
gets `UNAVAILABLE` and a sentence explaining what would enable it. This is the
same rule the gate already enforces everywhere, and it means the ambitious
version degrades instead of demanding a rewrite.

**mdt does not become a compute broker.** It does not hold provider credentials,
submit jobs, or manage quotas. `environment.target` declares where a run will
happen so the gate can say which machine its readings describe, and the
economics can price the same job at rates you supply. To train on a provider,
install mdt in the image and run it there. That boundary is worth more than the
convenience of a launch button, and crossing it is a different product with a
different failure surface.

## The record model

```
Project
  └── Model family
        └── Model version
              └── Training run
                    ├── Dataset snapshot
                    ├── Preflight report
                    ├── Resolved spec
                    ├── Events
                    ├── Checkpoints
                    ├── Metrics
                    ├── Evaluations
                    └── Artifacts
```

**History is append-only.** A rerun is another run. A changed dataset is a new
snapshot. An LR change mid-run is an event. Choosing checkpoint 2840 as the
final model is recorded. Nothing is overwritten, because the entire value of a
receipt is that it cannot drift from what happened.

A receipt today carries `fingerprints` for data, config, code, env and model,
plus `config_snapshot`, `checks`, `canary`, `economics`, `verdict` and
`coverage`. It gains exactly two things:

```json
"parent": "<receipt_id of the run this one descends from, or null>",
"dataset_snapshot": "<content id of the training data as it was>"
```

`parent` is what turns a list of runs into a tree. `dataset_snapshot` is what
lets a diff say "these 2,184 rows are new" instead of "the data hash changed".

## Measured, inferred, and the difference

The governing rule, unchanged and now load-bearing:

> **A check that could not run reports UNAVAILABLE. It never reads as a pass.**

Adding twenty probes that guess when they cannot measure would make mdt worth
less than it is today. So dtype selection is not "Ampere supports BF16", it is
loads → forward stable → backward stable → optimizer step stable → kernels
present → throughput measured → **selected**, with the measurement attached, and
UNAVAILABLE at the first step it could not perform.

This extends to anything mdt says about *why* a result differs. A diff screen
that reports "data changed, LR changed, following dropped 7%" is stating
measurements. A line reading "the regression is probably from the 1,109 new
examples" is a hypothesis. Both are useful. **They may not wear the same
typeface.** Inferences are labelled as such, carry the evidence that suggested
them, and are never the headline. The receipt records measurements only.

## Interventions have a budget

`mdt run` already restarts from checkpoints, detects stalls against the job's own
pace, and stops at a declared budget. The respec extends this to in-run
correction (rolling back and reducing LR on an instability), and that needs a
ceiling for the same reason cost does.

One automatic recovery is a footnote. Fourteen is a run whose result should not
be reported as clean. `run.max_interventions` is declared like every other
limit, each intervention is an event with its evidence, and passing the ceiling
is a finding, not a silent continuation.

The corollary: **`NEEDS_DECISION` should be rare, but "the automatic fix kept
firing" belongs in it.** Good reasons to stop and ask are an ambiguous dataset
license, a cleanup that materially changes the data, a candidate that exceeds
the cost limit, or two readings of "good" that imply different evals. "What
learning rate would you like" is not one of them.

## The five stages become record categories

Not a wizard, not "step 4 of 5". The same five names, reinterpreted:

| | was | is |
|---|---|---|
| **Data** | pick a file | exactly what trained it |
| **Plan** | fill in parameters | what mdt resolved, and why |
| **Preflight** | run the checks | what mdt proved, and what it could not |
| **Run** | watch a progress bar | what happened, as an event timeline |
| **Result** | read the receipt | whether it actually worked |

During a run the current category is marked. Afterwards none of them is: it is
the permanent record of a model, and every entry is reachable at any time. Stage
gating goes away, because there is nothing to gate when the work is already done.

Two surfaces carry the app:

**The live run.** A cockpit you do not operate. Header, loss, eval, throughput,
cost. Underneath, the event timeline, which is the part worth looking at:
started, dtype verified, batch size selected, checkpoint saved, eval improved,
instability detected, checkpoint restored, LR reduced, resumed. Every mdt
decision expands into the evidence behind it. That is explainability without a
chatbox, and mdt already has the decisions; they are currently rendered as log
lines.

**Model history.** The lineage tree, a model record, and the diff between any two
runs. This is where the Moondream table stops being something a person writes.

## The agent API

Small on purpose.

```
prepare_training_job()   # the long one: data, model, compute, probes, plan
start_training_job()
get_training_job()
compare_training_runs()
export_training_run()
```

`prepare_training_job` is minutes of work, so it returns a job handle
immediately and streams events. A synchronous call that blocks a coding agent
for six minutes is one every integrator wraps in a timeout, and the wrapping is
where the progress information gets lost.

## Order of work

1. **Five stages become record categories.** Remove gating, rename, reframe. The
   engine already believes this; only the UI disagrees.
2. **Events become first-class.** `stopped_reason`, `hung_reason`, restarts and
   budget stops are already decisions with reasons. Promote them out of the log,
   give them evidence, make them expandable.
3. **Lineage and diff.** Add `parent` and `dataset_snapshot` to the receipt, then
   build the tree and the two-run diff. Highest value per unit of work in this
   document, because four of the five fingerprints already exist. Validate
   against r1 → r2 → r3: the diff should reproduce section 5.5 of the Moondream
   report without a human reading six files.
4. **One probe, done properly.** Microbatch search, as an optional `Trainer`
   capability. OOM is the most common way a run dies and it is measurable
   without knowing anything about the objective. Everything learned here sets
   the pattern for dtype, LR range and attention backend.
5. Not the compute broker.

## What does not change

- Local by default. `mdt ui` binds `127.0.0.1` and the app makes no outbound
  request except the Hugging Face fetch you explicitly ask for.
- Receipts are the registry. There is no second database, so the record cannot
  disagree with what happened.
- Approval is bound to the config hash. An imported config is inert until a
  person approves it, and editing one field voids that.
- Trainers are found by reading files, never by importing them.
- Every defect this tool finds in itself gets a permanent id in
  [FINDINGS.md](../FINDINGS.md), and nothing is deleted.

## The risk worth naming

"No chat, no setup wizard, no parameter cockpit" is coherent, and it means the
app has no way in that does not route through an agent that has already
integrated mdt. The five-stage app is currently the only path by which somebody
finds this tool without having already decided to use it. Turning it into a
viewer is right for the product and a real cost to distribution. It is a
deliberate trade, not an oversight.
