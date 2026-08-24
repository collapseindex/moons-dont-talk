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
