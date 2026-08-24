# Moonwatch

**Working tagline:** **Don't launch blind.**

**Category:** ML training preflight / training-run verification

**Status:** Concept PRD — v0

---

## 1. Product Summary

Moonwatch is a verification layer that sits **before expensive ML training runs**.

It does not train models.

It does not optimize models.

It does not replace PyTorch, Hugging Face Trainer, TRL, Accelerate, DeepSpeed, Slurm, or cloud schedulers.

Moonwatch answers one question:

> **Has this training run earned the right to scale?**

Before a user launches a full training job, Moonwatch:

1. Inspects the training data, configuration, environment, and dependencies.
2. Fingerprints the exact artifacts being tested.
3. Runs a cheap, bounded canary training job.
4. Measures runtime behavior.
5. Tests checkpoint write + restore.
6. Estimates full-run runtime and cost.
7. Evaluates declared launch requirements.
8. Produces a machine-readable **PASS / WARN / FAIL** receipt.
9. Invalidates that receipt if the underlying training artifacts change.

The user should be able to know that a training run is mechanically ready **before lighting up expensive compute**.

---

# 2. Problem

Training jobs often fail for stupid reasons.

Not interesting research reasons.

Stupid reasons.

Examples:

* train/validation leakage
* duplicated or malformed examples
* unexpected sequence lengths
* bad label mappings
* wrong model/tokenizer revision
* misconfigured gradient accumulation
* output path failure
* checkpoint cannot restore
* loss becomes NaN
* GPU is mostly waiting on the dataloader
* memory headroom is too small
* actual throughput is far below expectation
* projected cost is much higher than expected
* training configuration changed after the test run
* expensive full run launched without anyone proving the pipeline works

Many of these failures are detectable **before or during a tiny run**.

Today the typical workflow is:

```text
configure
    ↓
launch
    ↓
hope
    ↓
watch dashboard
    ↓
discover problem
    ↓
burn money
```

Moonwatch changes it to:

```text
configure
    ↓
inspect
    ↓
canary
    ↓
verify
    ↓
PASS / WARN / FAIL
    ↓
launch
```

---

# 3. Core Product Thesis

Training infrastructure has plenty of tools for **running** jobs and plenty of tools for **observing** jobs.

Moonwatch exists to **challenge whether the job should run at scale in the first place**.

The core distinction:

**Training framework:** run the training job.

**Observability platform:** tell me what the training job is doing.

**Moonwatch:** prove the training job deserves to launch.

---

# 4. Initial Target User

## Primary user

ML engineers and applied researchers running:

* supervised fine-tuning
* classifier training
* LoRA / QLoRA
* instruction tuning
* small-to-medium PyTorch jobs
* Hugging Face Trainer jobs
* TRL jobs
* Accelerate-based jobs

Initial target scale:

**1–8 GPUs.**

Moonwatch should deliberately **not** begin by claiming support for frontier-scale distributed pretraining.

That comes later, if earned.

---

## Economic buyer

Eventually:

* Head of ML Platform
* Research Infrastructure lead
* ML Engineering manager
* AI infrastructure lead
* CTO at an AI company
* finance / FinOps teams responsible for GPU spend

Their question is not:

> “Is Moonwatch cool?”

It is:

> **“How much bad compute did Moonwatch stop us from launching?”**

---

# 5. Product Principles

## 5.1 Evidence before confidence

Moonwatch should never say:

> “Looks good!”

without showing why.

Every verdict should have evidence.

---

## 5.2 Hard gates and diagnostics are different

Some failures invalidate a run.

Others merely deserve attention.

Example:

```text
[FAIL] checkpoint-restore
       checkpoint could not be restored

[WARN] gpu-utilization
       median utilization was 63%
```

A low GPU-utilization number does not automatically mean the training run is invalid.

A checkpoint that cannot restore may.

Moonwatch must not turn every anomaly into a catastrophic verdict.

---

## 5.3 Cheap evidence before expensive evidence

Anything knowable without training should be checked before starting a GPU.

Anything knowable from 200 steps should be checked before running 200,000.

---

## 5.4 Exact artifact identity matters

A canary only verifies what was actually tested.

If the user changes:

* dataset
* splits
* model revision
* tokenizer
* training code
* training config
* optimizer config
* package environment
* Moonwatch engine version

then the old canary receipt is no longer valid for the new run.

---

## 5.5 Moonwatch does not establish model quality

A mechanically sound training run can still produce a useless model.

Moonwatch should explicitly distinguish:

```text
TRAINING MECHANICS: VERIFIED

MODEL QUALITY: NOT ESTABLISHED
```

Moonwatch does not determine whether:

* the research objective is good
* the architecture is appropriate
* the dataset represents the intended construct
* the final model is useful
* the model is safe
* the training objective is theoretically justified

---

## 5.6 Coverage must always be visible

A green result must never conceal what Moonwatch did not test.

Example:

```text
READY TO SCALE

18 / 18 applicable checks passed
5 checks not applicable
4 checks unavailable in this environment

Multi-node networking: NOT TESTED
Distributed checkpoint recovery: NOT TESTED
```

---

# 6. Core User Flow

## Step 1 — Initialize

```bash
moonwatch init
```

Creates:

```text
moonwatch.yaml
```

The user declares:

* training command
* framework
* dataset locations
* expected training duration
* budget
* canary size
* checkpoint expectations
* launch requirements

---

## Step 2 — Plan

```bash
moonwatch plan
```

No expensive run yet.

Moonwatch examines:

### Data

* train/validation overlap
* exact duplicates
* near duplicates where supported
* malformed examples
* missing labels
* label distribution
* token length distribution
* extreme examples
* empty records
* split sizes

### Configuration

* effective batch size
* gradient accumulation
* sequence length
* training steps
* checkpoint frequency
* evaluation frequency
* precision settings
* quantization configuration
* obvious incompatible combinations

### Environment

* GPU visibility
* GPU type
* CUDA/runtime
* available memory
* package versions
* model revision
* tokenizer revision
* output path
* disk space
* write permissions

### Estimated economics

When possible:

```text
Estimated training steps
Estimated token volume
Estimated GPU hours
Estimated cost range
```

Output:

```text
MOONWATCH PLAN

Data
  [PASS] train-val-overlap
  [PASS] duplicate-examples
  [WARN] class-balance
  [PASS] token-length

Environment
  [PASS] gpu-visible
  [PASS] output-write
  [PASS] model-revision-pinned
  [PASS] tokenizer-revision-pinned

Projected
  training steps      18,400
  GPU hours           6.1–7.0
  estimated cost      $311–$357

READY FOR CANARY
```

---

# 7. Canary Run

Command:

```bash
moonwatch canary
```

The default canary should be bounded by **both steps and cost**.

Example:

```yaml
canary:
  max_steps: 200
  max_cost_usd: 10
```

Whichever limit is reached first ends the canary.

Moonwatch captures:

* step time
* loss
* gradient anomalies where available
* GPU memory
* GPU utilization
* CPU utilization
* dataloader behavior
* examples/sec
* tokens/sec
* checkpoint activity
* validation activity
* runtime errors
* actual canary cost

---

# 8. Canary Checks

## 8.1 Training health

Initial checks:

* loss is finite
* no NaN
* no Inf
* training actually advances
* parameters are updating where observable
* step times are not catastrophically unstable
* training process exits cleanly

Example:

```text
[PASS] finite-loss
[PASS] training-progress
[WARN] step-time-variance
```

---

## 8.2 Memory

Capture:

* peak allocated VRAM
* reserved VRAM
* estimated headroom
* observed batch behavior

Example:

```text
Peak VRAM        21.7 GB
Available        24.0 GB
Headroom          2.3 GB

[WARN] memory-headroom
       only 9.6% observed headroom
```

Do not pretend a small canary perfectly predicts multi-GPU scale behavior.

---

## 8.3 Throughput

Capture:

* samples/sec
* tokens/sec
* sec/step
* throughput variance

Project full-run duration from observed behavior.

Example:

```text
Observed       812 samples/sec
Projected      6.8 hours
Range          6.3–7.5 hours
```

---

## 8.4 Resource utilization

Initial diagnostic:

```text
GPU utilization     68%
CPU utilization     92%
Loader wait         elevated
```

Moonwatch may report:

```text
[WARN] dataloader-starvation
```

but should not claim the precise root cause unless evidence supports it.

---

# 9. Checkpoint Verification

This should be a first-class feature.

A checkpoint is not considered valid because a file exists.

Moonwatch should:

1. force/create a checkpoint during the canary
2. verify expected files exist
3. record hashes
4. terminate the canary
5. reload the checkpoint
6. resume training
7. verify that execution continues

Output:

```text
CHECKPOINT

write       PASS
hash        PASS
reload      PASS
resume      PASS
```

Or:

```text
[FAIL] checkpoint-resume
       optimizer state could not be restored

DO NOT SCALE
```

---

# 10. Launch Requirements

Users should declare requirements rather than allowing Moonwatch to invent them.

Example:

```yaml
requirements:

  budget:
    max_usd: 500

  runtime:
    max_hours: 8

  checkpoint:
    restore_required: true

  data:
    max_train_val_overlap_pct: 0
    max_duplicate_pct: 1

  memory:
    minimum_headroom_pct: 10

  throughput:
    minimum_samples_per_sec: 600
    severity: warn
```

Moonwatch then evaluates the user's own launch criteria.

---

# 11. Gate

Command:

```bash
moonwatch gate
```

Example:

```text
MOONWATCH LAUNCH GATE

Data
  [PASS] train-val-overlap
  [PASS] duplicate-examples
  [PASS] malformed-records

Training
  [PASS] finite-loss
  [PASS] training-progress
  [WARN] gpu-utilization

Checkpoint
  [PASS] write
  [FAIL] restore

Economics
  [PASS] projected-runtime
  [PASS] projected-budget

Coverage
  21 / 21 applicable checks ran
  5 checks not applicable

BROKEN

DO NOT SCALE
```

Exit code should be nonzero when the launch gate fails.

This allows use in:

* shell pipelines
* GitHub Actions
* CI
* schedulers
* internal training systems

---

# 12. Launch Receipt

Every successful gate produces a cryptographically identifiable **launch receipt**.

Example:

```text
moonwatch receipt: mw_8f2d1a
```

Receipt contains fingerprints for:

```text
dataset manifest
training split
validation split
training code commit
training configuration
model revision
tokenizer revision
dependency lock
GPU/runtime environment
Moonwatch engine version
canary telemetry
checkpoint artifact
launch requirements
cost projection
gate result
```

---

# 13. Receipt Invalidation

Before full launch, Moonwatch recomputes the fingerprints.

Example:

```text
moonwatch verify mw_8f2d1a
```

If something changed:

```text
LAUNCH RECEIPT INVALID

training config drift detected

gradient_accumulation_steps
  canary: 8
  current: 16

Run a new canary before scaling.
```

This is a core product behavior.

The user must not be allowed to test **A** and then quietly launch **B** under A's receipt.

---

# 14. Full Launch

Eventually:

```bash
moonwatch launch
```

Moonwatch verifies the receipt and then invokes the declared training command.

Example:

```text
VERIFYING RECEIPT...

dataset      MATCH
code         MATCH
config       MATCH
model        MATCH
tokenizer    MATCH
environment  MATCH

LAUNCH AUTHORIZED
```

Then Moonwatch gets out of the way.

It is not the training scheduler.

---

# 15. Initial Check Families

## Data

* exact train/validation overlap
* duplicate examples
* missing labels
* malformed records
* empty examples
* class distribution
* token-length extremes
* split integrity

## Configuration

* effective batch calculation
* checkpoint configuration
* validation configuration
* sequence length sanity
* mixed precision compatibility
* quantization compatibility
* model/tokenizer compatibility

## Environment

* GPU available
* required memory available
* CUDA/runtime visible
* output location writable
* disk capacity
* model revision pinned
* tokenizer revision pinned
* package/environment fingerprint

## Runtime

* non-finite loss
* training progress
* extreme step-time instability
* utilization diagnostics
* memory headroom
* throughput

## Checkpoint

* checkpoint created
* expected state present
* readable
* reloadable
* resumable

## Economics

* canary spend
* projected GPU hours
* projected runtime
* projected full-run spend
* budget threshold

## Integrity

* canary/current dataset match
* canary/current config match
* canary/current code match
* canary/current model match
* Moonwatch engine drift

---

# 16. Negative Testing

No Moonwatch check should ship merely because it sounds reasonable.

Every hard check must have a planted defect proving that it fires.

Examples:

### train-val-overlap

Create a known contaminated split.

Moonwatch must detect it.

### checkpoint-restore

Corrupt the checkpoint.

Moonwatch must block it.

### config-drift

Modify the config after the canary.

Moonwatch must invalidate the receipt.

### NaN detection

Plant a training condition that produces NaN.

Moonwatch must detect it.

### output-write

Make the checkpoint directory unwritable.

Moonwatch must catch it before launch.

---

# 17. Moonwatch Test Corpus

Maintain a reproducible corpus of deliberately broken training jobs.

Possible planted defects:

```text
train/validation leakage
duplicate examples
incorrect label mapping
empty examples
extreme sequence lengths
model/tokenizer mismatch
broken output path
bad checkpoint
checkpoint restore failure
config drift
dependency drift
NaN loss
artificial dataloader slowdown
memory boundary
incorrect cost accounting
missing validation data
```

Every release of Moonwatch runs against:

1. known broken jobs
2. known clean controls

Score separately:

```text
DEFECT RECALL
How many planted failures did Moonwatch catch?

FALSE BLOCK RATE
How many clean runs did Moonwatch incorrectly stop?
```

Do **not** collapse those into one flattering score.

---

# 18. OSS / Commercial Structure

## Open-source core

The local verification layer should be transparent.

Free:

* CLI
* all basic checks
* local canary
* receipts
* JSON output
* framework adapters
* planted-defect tests
* local reports

Developers should be able to inspect why Moonwatch blocked their run.

---

## Paid control plane

Organizations pay for coordination and accumulated intelligence.

Potential paid features:

* centralized launch policies
* organization-wide receipts
* run history
* team dashboards
* GPU-spend accounting
* saved-compute estimates
* policy approval workflow
* Slack notifications
* CI integrations
* scheduler integrations
* SSO / RBAC
* audit retention
* self-hosted enterprise deployment
* custom adapters
* fleet baselines
* organization-specific thresholds

---

# 19. Long-Term Moat

The checks themselves should not be the moat.

The moat becomes the accumulated training-failure intelligence.

Over time Moonwatch may learn things like:

```text
This symptom cluster preceded an OOM in
74% of comparable runs.

This configuration produces unusually
low throughput on this GPU family.

Runs with this checkpoint warning later
failed recovery 61% of the time.

This dataloader signature historically
wastes 18–24% of GPU time.
```

The valuable dataset becomes:

```text
configuration
+
hardware
+
runtime symptoms
+
failure
+
root cause
+
remediation
+
outcome
```

Anyone can copy a check.

They cannot instantly recreate years of observed training failures and remediation outcomes.

---

# 20. Privacy

Training data is sensitive.

Default behavior:

**Moonwatch sends nothing to a hosted service.**

Local mode must work entirely offline where possible.

Hosted telemetry should be opt-in.

Raw:

* training examples
* prompts
* labels
* checkpoints
* weights
* source code

should never be uploaded by default.

Enterprise customers should have a self-hosted option.

---

# 21. MVP

Moonwatch v0 should be intentionally small.

Support:

**Frameworks**

* PyTorch
* Hugging Face Trainer
* TRL

**Training**

* classifier training
* SFT
* LoRA
* QLoRA

**Hardware**

* single GPU first

**Checks**

Approximately 15–25 high-confidence checks.

**Core commands**

```bash
moonwatch init
moonwatch plan
moonwatch canary
moonwatch gate
moonwatch verify
```

**Artifacts**

```text
moonwatch.yaml
canary.jsonl
receipt.json
report.txt
```

No SaaS required for v0.

---

# 22. v0 Success Criteria

Moonwatch v0 succeeds if it can demonstrate:

### Detection

Catch a high fraction of deliberately planted training defects.

### Precision

Rarely block clean control runs.

### Economics

Generate reasonably calibrated runtime and cost estimates from canaries.

### Integrity

Detect any relevant artifact drift after the canary.

### Recovery

Reliably prove checkpoint resume behavior.

### Usability

A researcher should be able to add Moonwatch to a normal Hugging Face training project in **under 10 minutes**.

---

# 23. What Moonwatch Is NOT

Not:

* a new training framework
* a GPU scheduler
* a generic observability platform
* Weights & Biases replacement
* MLflow replacement
* hyperparameter optimizer
* AutoML platform
* model benchmark
* model safety evaluator
* distributed-training framework
* “AI that trains your AI”
* another dashboard company

Moonwatch should remain a **narrow verification layer**.

---

# 24. Positioning

Bad:

> AI-powered ML training optimization platform.

No.

Better:

> **Moonwatch checks training runs before they become expensive training runs.**

Or:

> **Don't launch blind.**

Or:

> **Preflight for ML training.**

Or:

> **Prove the run before you scale the run.**

---

# 25. Example Homepage

## Moonwatch

### Don't launch blind.

Catch broken data, configs, checkpoints, and runtime failures **before they burn serious compute**.

```bash
moonwatch plan
moonwatch canary
moonwatch gate
```

```text
CHECKPOINT RESTORE       FAIL
TRAIN / VAL LEAKAGE      PASS
LOSS HEALTH              PASS
GPU MEMORY               PASS
PROJECTED COST           $12,840

DO NOT SCALE
```

**Your trainer trains. Moonwatch checks the trainer.**

---

# 26. The Economic Pitch

Moonwatch should ultimately quantify:

```text
Protected compute

Avoided launches

Estimated compute saved

Failures caught before scale

Cost of Moonwatch

Net avoided spend
```

Example:

```text
Last 30 days

Training spend protected     $481,000
Runs preflighted                    62
Runs blocked                         7
Confirmed bad launches avoided       5
Estimated compute avoided      $38,700
```

That is what turns Moonwatch from an OSS utility into something an organization can justify paying serious money for.

---

# 27. Product North Star

Moonwatch wins when teams develop the habit:

> **If Moonwatch hasn't signed the receipt, the GPUs don't launch.**

That is the end state.

Not another dashboard.

Not another pile of charts.

A trusted gate between:

```text
"I think this is ready."
```

and

```text
"Spend the money."
```
