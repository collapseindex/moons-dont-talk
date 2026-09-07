"""Config sanity: the numbers in the job have to agree with each other."""

from __future__ import annotations

from ..config import JobConfig
from ..findings import FAIL, NA, PASS, PHASE_PLAN, UNAVAILABLE, WARN, Finding


def run_config_checks(cfg: JobConfig) -> list[Finding]:
    t, req = cfg.train, cfg.requirements
    out: list[Finding] = []

    if t.max_steps is None:
        out.append(Finding("config-max-steps", UNAVAILABLE, "train.max_steps not set; runtime projection will be unavailable", PHASE_PLAN))
    elif t.max_steps <= 0:
        out.append(Finding("config-max-steps", FAIL, f"train.max_steps must be positive, got {t.max_steps}", PHASE_PLAN))
    else:
        out.append(Finding("config-max-steps", PASS, f"max_steps {t.max_steps:,}", PHASE_PLAN, {"max_steps": t.max_steps}))

    if t.per_device_batch_size is None:
        out.append(Finding("config-effective-batch", NA, "per_device_batch_size not set", PHASE_PLAN))
    else:
        eff = t.per_device_batch_size * max(1, t.grad_accum) * max(1, t.num_devices)
        bad = t.per_device_batch_size <= 0 or t.grad_accum <= 0 or t.num_devices <= 0
        out.append(
            Finding(
                "config-effective-batch",
                FAIL if bad else PASS,
                f"effective batch = {t.per_device_batch_size} x {t.grad_accum} accum x {t.num_devices} devices = {eff}"
                + ("; accumulation is the trainer's to honour, mdt only passes it as ctx.grad_accum" if t.grad_accum > 1 else ""),
                PHASE_PLAN,
                {"effective_batch": eff},
            )
        )

    if t.max_steps is None or t.max_steps <= 0:
        out.append(Finding("config-checkpoint-cadence", UNAVAILABLE, "needs a valid train.max_steps", PHASE_PLAN))
    elif t.checkpoint_every is None or t.checkpoint_every <= 0:
        out.append(Finding("config-checkpoint-cadence", FAIL, "train.checkpoint_every not set: the run would never checkpoint", PHASE_PLAN))
    elif t.checkpoint_every > t.max_steps:
        out.append(
            Finding(
                "config-checkpoint-cadence",
                FAIL,
                f"checkpoint_every {t.checkpoint_every:,} > max_steps {t.max_steps:,}: no checkpoint would ever be written",
                PHASE_PLAN,
            )
        )
    else:
        n = t.max_steps // t.checkpoint_every
        out.append(Finding("config-checkpoint-cadence", PASS, f"{n} checkpoints over the run (every {t.checkpoint_every:,} steps)", PHASE_PLAN, {"checkpoints": n}))

    if t.max_steps is None or t.max_steps <= 0:
        out.append(Finding("config-eval-cadence", UNAVAILABLE, "needs a valid train.max_steps", PHASE_PLAN))
    elif t.eval_every is None or t.eval_every <= 0:
        out.append(Finding("config-eval-cadence", WARN, "train.eval_every not set: no evaluation during the run", PHASE_PLAN))
    elif t.eval_every > t.max_steps:
        out.append(Finding("config-eval-cadence", WARN, f"eval_every {t.eval_every:,} > max_steps {t.max_steps:,}: no evaluation would run", PHASE_PLAN))
    else:
        out.append(Finding("config-eval-cadence", PASS, f"evaluates every {t.eval_every:,} steps", PHASE_PLAN))

    if t.learning_rate is None:
        out.append(Finding("config-learning-rate", NA, "train.learning_rate not set", PHASE_PLAN))
    elif t.learning_rate <= 0:
        out.append(Finding("config-learning-rate", FAIL, f"learning_rate must be positive, got {t.learning_rate}", PHASE_PLAN))
    elif t.learning_rate > req.max_learning_rate_warn:
        out.append(Finding("config-learning-rate", WARN, f"learning_rate {t.learning_rate} is unusually high (warn above {req.max_learning_rate_warn})", PHASE_PLAN))
    else:
        out.append(Finding("config-learning-rate", PASS, f"learning_rate {t.learning_rate}", PHASE_PLAN))
    return out
