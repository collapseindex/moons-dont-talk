# Findings

A public ledger of what the tool got wrong, what the tests taught, and what
changed because of it. Entries are never deleted. Same rule as dinostomp:
a defect disclosed beats a defect quietly fixed.

Format: `F-NNN (date) title`, then what happened, what it means, what changed.

---

### F-001 (2026-08-24) An absurd learning rate did not produce NaN

**What happened.** The first live test against a real Hugging Face `Trainer`
(tiny random GPT-2, CPU) planted a learning rate of 1e9 expecting
`canary-finite-loss` to fire. It did not. With AdamW and Trainer's default
gradient clipping (`max_grad_norm=1.0`), fp32 never overflowed; the weights
saturated and the loss went from 5.30 to exactly 0.0000 within 12 steps. The
gate cleared the run with a single WARN on the config.

**What it means.** "NaN detection" is not "bad learning-rate detection." A
loss pinned at zero a dozen steps from random init is a symptom of saturation
or label leakage, never of learning, and the gate had no name for it.

**What changed.** Added `canary-loss-collapse` (WARN when any reported loss
is at or below 1e-6 during the canary), a `zero_loss` fault in the toy trainer
to plant it, and the corpus case `loss_collapse_to_zero`. The HF example in
`examples/mdt_hf.yaml` remains the live reproduction: set `--lr 1e9` and the
gate now WARNs twice (config and collapse) instead of once.

### F-002 (2026-08-24) YAML read `1.0e9` as a string and a check crashed

**What happened.** The same live test crashed inside `config-learning-rate`
with `'<=' not supported between 'str' and 'int'`. YAML 1.1 (PyYAML) only
parses an exponent as a float when the exponent carries a sign (`1.0e+9`);
`1.0e9` is a string.

**What it means.** A config value the loader did not validate reached a check
and took the whole gate down with a traceback, which is the one thing a gate
must never do: a crash is neither PASS nor FAIL.

**What changed.** The loader now coerces numeric fields from strings and
raises a `ConfigError` naming the field when it cannot (`train.learning_rate
must be a number, got 'fast'`). Covered by `tests/test_config.py`.

### F-003 (2026-08-24) HF adapter reported losses one step late

**What happened.** The first live run showed "12 step events received" and
"all 11 losses finite": the adapter emitted the step event in `on_step_end`,
before `Trainer` logged that step's loss in `on_log`, so every loss was
attached to the following step and the first was empty.

**What changed.** The adapter holds each step until its `on_log` arrives and
flushes it without a loss only if the next step comes first. 12 of 12 losses
now line up with their steps.

### F-004 (2026-08-24) The disk check passed on 8 exabytes of free space

**What happened.** The first gate on a rented GPU (Modal, T4) printed
`env-disk-free PASS: 8589934592.0 GB free`. The container's overlay
filesystem reports a number no disk has, and the check compared it to the
5 GB minimum and passed it.

**What it means.** A check that passes on nonsense is worse than one that
says it cannot see. In a container the real limit is the volume or the
ephemeral disk quota, neither of which `shutil.disk_usage` on an overlay
reports. The gate had verified nothing and said PASS.

**What changed.** `env-disk-free` reports UNAVAILABLE when the reported free
space exceeds 1 PB (`DISK_FREE_PLAUSIBLE_MAX_GB`), naming the probe path and
the implausible number. Covered by `tests/test_env.py` with the exact figure
Modal returned. Everything else on the T4 run held: GPU visible, peak memory
reported, checkpoint written on the GPU and restored in a fresh process.

### F-005 (2026-08-24, CLOSED) The collapse floor was finer than HF Trainer can report

**What happened.** The first real-model run (pythia-160m, A10G, lr 5e-4, 240
synthetic rows) tripped `canary-loss-collapse`: 8.78 to 0.0000 by the third
step. Everything else passed, including a 977 MB checkpoint written on the GPU
and restored in a fresh process.

**What it means.** Two things, one resolved and one not. Resolved: HF Trainer
logs `loss` rounded to four decimals, so "0.0000" means "below 5e-5", and the
check's 1e-6 floor was asking a question the source cannot answer. Unresolved:
whether this run is a 160M model legitimately memorizing a 24-word toy corpus
in three steps, or something degenerate in the collator or label masking. The
WARN is correct either way ("confirm before trusting"), but the tool cannot yet
tell the two apart, and it should say which.

**What changed.** The floor is now 1e-4, and the protocol gained an optional
`loss_resolution` field: an adapter that can only report coarse losses says
so, and the collapse floor rises to match. The HF adapter reports 1e-4.
**Resolution.** Reproduced on pythia-410m (CPU, full precision, same data,
same lr): label masking was normal (7 to 11 label tokens per 32-token row),
and the loss went 8.60, 15.48, 2210.78, 1501.48 with held-out val at 12,076.
The recipe is destructive for pythia at lr 5e-4; the 160m "0.0000" was
saturation, F-001's shape, not memorization. The WARN was correct. The
reproduction surfaced F-006.

### F-006 (2026-08-24) A 250x loss explosion only earned a WARN

**What happened.** The F-005 reproduction (pythia-410m, lr 5e-4) diverged
while staying finite: loss 8.6 to 2,211 in three steps, grad norm to 7,908.
`canary-finite-loss` passed (nothing was NaN) and the only check that
noticed was `canary-loss-trend`, a soft WARN meant for "did not improve."

**What it means.** Divergence and non-improvement are different failures with
different remedies, and a gate that files a blown-up run under "maybe noisy"
will clear it. Finite is not the same as fine.

**What changed.** Added `canary-loss-divergence`: FAIL when loss rises past
`requirements.max_loss_blowup_factor` (default 10x) its opening level. A
`diverge` fault in the toy trainer plants it; corpus case
`loss_divergence_finite`.
