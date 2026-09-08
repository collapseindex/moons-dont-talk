"""Setup form sections and local, keyboard-accessible field explanations."""

from __future__ import annotations

import html
import json
from typing import Any

from .pixel_art import scene_card


_ICONS = {
    "model": '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
    "training": '<path d="M4 18V6m0 12h16M7 14l4-5 4 3 5-7"/>',
    "budget": '<path d="M12 3 4 6v6c0 5 8 9 8 9s8-4 8-9V6l-8-3Z"/>'
              '<path d="m8 12 3 3 5-6"/>',
    "where": '<rect x="3" y="4" width="18" height="12" rx="2"/>'
             '<path d="M8 20h8M12 16v4M7 8h2m2 0h6M7 12h6"/>',
    "advanced": '<path d="M4 7h8m4 0h4M4 17h3m4 0h9"/>'
                '<circle cx="14" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
}


def _icon(name: str) -> str:
    return ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true" focusable="false">{_ICONS[name]}</svg>')


def _heading(name: str, title: str, subtitle: str) -> str:
    return (f'<header class="setup-heading"><span class="setup-icon">{_icon(name)}</span>'
            f'<div><h2>{title}</h2><p>{subtitle}</p></div></header>')


def _field(key: str, label: str, tip: str, control: str) -> str:
    label_id = ' id="mlabel"' if key == "model" else ""
    control = control.replace(f'id="{key}"', f'id="{key}" aria-describedby="help-{key}"', 1)
    return (f'<div class="setup-field"><div class="field-label">'
            f'<label for="{key}"{label_id}>{label}</label>'
            f'<button type="button" class="field-help" aria-label="About {label}" '
            f'aria-controls="help-{key}" aria-expanded="false">i</button>'
            f'<span class="field-tip" role="tooltip" id="help-{key}">{tip}</span>'
            f'</div>{control}</div>')


def _input(key: str, label: str, tip: str, value: Any, kind: str = "text") -> str:
    escaped = html.escape(str(value if value is not None else ""), quote=True)
    return _field(key, label, tip, f'<input id="{key}" type="{kind}" value="{escaped}">')


def _model_section(c: dict, trainer: str, note: str, dataset: str, source: str) -> str:
    model = c.get("model") or {}
    choices = {"hf": "Hugging Face", "local": "Local model", "api": "API endpoint",
               "none": "Build from scratch"}
    options = "".join(f'<option value="{key}"{" selected" if key == source else ""}>'
                      f'{label}</option>' for key, label in choices.items())
    return ('<section class="setup-section setup-model">'
            + _heading("model", "Choose your starting point", "Connect your trainer, data, and model.")
            + _field("trainer", "Trainer", "The Python class that builds and trains your model. "
                     "Use module:Class, for example my_trainer:MyTrainer. The picker reads files "
                     "without executing them.", trainer)
            + note + '<div class="setup-fields">'
            + _field("msource", "Model source", "Choose how to describe your starting model. "
                     "Your trainer must support this source. Choosing an option does not download "
                     "a model or contact an API.",
                     f'<select id="msource" data-fn-change="srcChanged">{options}</select>')
            + _input("model", "Model", "The repository ID, local path, or endpoint your trainer "
                     "uses. For Hugging Face, use the organization/model format.", model.get("name", ""))
            + '</div><div class="setup-dataset"><span class="setup-dot"></span>'
            + f'<div>{dataset}</div><a href="/data">Choose data →</a></div></section>')


def _training_section(c: dict) -> str:
    train = c.get("train", {})
    return ('<section class="setup-section">'
            + _heading("training", "Shape the run", "Set the pace and save your progress.")
            + '<div class="setup-fields">'
            + _input("steps", "Max steps", "The target step count for the run, including steps "
                     "already completed when resuming. This is a step limit, not an epoch count.",
                     train.get("max_steps", 400), "number")
            + _input("batch", "Batch size", "Examples per device in each batch. Larger batches "
                     "usually need more memory. Gradient accumulation is under Advanced.",
                     train.get("per_device_batch_size", 8), "number")
            + _input("lr", "Learning rate", "How large the optimizer's updates are. "
                     "Scientific notation is accepted: 2e-4 means 0.0002. A useful value depends "
                     "on your model and training objective.", train.get("learning_rate", "2e-4"))
            + _input("ckpt", "Save every · steps", "Write a checkpoint at this step interval. "
                     "After a crash, work since the last complete checkpoint must be repeated. "
                     "A checkpoint still depends on your trainer saving the state it needs.",
                     train.get("checkpoint_every", 50), "number")
            + '</div></section>')


#: The provider names Setup offers. `other` covers anything not listed, and the
#: point of every non-local value is the same: the gate is measuring a machine
#: that is not the one the run will use.
TARGET_CHOICES = (("local", "This machine"), ("modal", "Modal"),
                  ("runpod", "RunPod"), ("other", "Somewhere else"))


def _where_section(c: dict, detected: object) -> str:
    """Where the run happens, and what that costs per hour.

    Grouped away from Budget because these are facts about a machine, and the
    budget is a limit you choose. The device count lives here and in the cost
    projection, and nowhere was it visible before.
    """
    env = c.get("environment") or {}
    target = env.get("target") or "local"
    options = "".join(f'<option value="{key}"{" selected" if key == target else ""}>{label}</option>'
                      for key, label in TARGET_CHOICES)
    seen = ""
    if isinstance(detected, int):
        seen = (f'<p class="note" id="devices-seen">This machine has '
                f'<strong>{detected}</strong> GPU(s) visible right now. Preflight compares that '
                f'with what you declare.</p>')
    return ('<section class="setup-section setup-where">'
            + _heading("where", "Where it runs", "mdt runs where you start it. Say where that is.")
            + _field("target", "Compute", "Where this run will actually happen. mdt does not "
                     "launch anything remotely: to train on a provider, install mdt in the image "
                     "and run it there. Declaring a provider tells preflight that its machine "
                     "checks measured this machine and not the one that will do the work.",
                     f'<select id="target">{options}</select>')
            + '<div class="setup-fields">'
            + _input("devices", "Devices", "Accelerators this run gets. It multiplies both the "
                     "projected cost and the effective batch size, so a wrong number is wrong "
                     "twice. Preflight fails when it disagrees with the GPUs it can see here.",
                     (c.get("train") or {}).get("num_devices", 1), "number")
            + _input("rate", "Rate · USD per device-hour", "Hourly price of one device, supplied "
                     "by you. mdt does not look up prices. Other provider charges, such as "
                     "storage and egress, are not included.",
                     (c.get("economics") or {}).get("gpu_hourly_usd", 2.10))
            + _input("device_name", "Accelerator", "Optional label for what you expect, such as "
                     "A100-40GB. It is recorded on the receipt and never verified.",
                     env.get("device", ""))
            + '</div>' + seen + '</section>')


def _budget_section(c: dict) -> str:
    req = c.get("requirements", {})
    return ('<section class="setup-section setup-budget">'
            + _heading("budget", "Keep it within budget", "The run stops when a declared limit is reached.")
            + '<div class="setup-fields">'
            + _input("hours", "Time limit · hours", "Maximum runtime in hours. The runner monitors "
                     "elapsed time and stops at your limit. Leave empty for no time limit.",
                     req.get("max_hours", 4))
            + _input("cost", "Spend limit · USD", "Maximum computed run cost. It uses your hourly "
                     "rate and device count, not a bill from your provider. A spend limit needs a "
                     "rate. Leave empty for no spend limit.", req.get("max_cost_usd", 20))
            + _input("out", "Output folder", "Folder for this job's checkpoints, telemetry, "
                     "receipts, and dashboards. Use a separate folder for each experiment.",
                     c.get("train", {}).get("output_dir", "runs/exp1"))
            + '</div></section>')


def _advanced_section(c: dict) -> str:
    return ('<details class="setup-section setup-advanced"><summary>'
            f'<span class="setup-icon">{_icon("advanced")}</span>'
            '<span><strong>Advanced settings</strong><small>Accumulation, seed, revision, and custom parameters</small>'
            '</span><span class="setup-chevron" aria-hidden="true">⌄</span></summary>'
            '<div class="setup-fields">'
            + _input("accum", "Gradient accumulation", "Batches accumulated before an optimizer "
                     "update. This can increase effective batch size without fitting a larger batch "
                     "in memory. Your trainer must implement accumulation.",
                     c.get("train", {}).get("grad_accum", 1), "number")
            + _input("seed", "Random seed", "Starting seed for random operations. Keeping it fixed "
                     "helps reproduce a run, but does not guarantee identical results across "
                     "hardware or nondeterministic operations.", c.get("run", {}).get("seed", 0), "number")
            + _input("rev", "Model revision", "Pin the Hugging Face model to a specific commit hash. "
                     "Floating revisions such as main can change. An empty revision earns a gate "
                     "warning, or a failure if your config requires a pinned revision.",
                     (c.get("model") or {}).get("revision", ""))
            + _input("extra", "Custom parameters · JSON", "A JSON object of extra settings your "
                     "trainer reads through ctx.get(...), such as a LoRA rank. An empty object {} "
                     "adds nothing. These values only work if your trainer uses them.",
                     json.dumps(c.get("params") or {}))
            + '</div></details>')


def setup_form(c: dict, trainer: str, note: str, dataset: str, source: str,
               detected_gpus: object = None) -> str:
    """Render grouped settings while retaining the config API's field IDs.

    Args:
        c: Current job configuration.
        trainer: Escaped trainer control markup.
        note: Escaped trainer discovery note.
        dataset: Escaped dataset status markup.
        source: Selected model source.
        detected_gpus: GPUs visible on this machine, or None when nothing could
            count them. Shown beside the device field so a mismatch is visible
            while it is being typed rather than at preflight.
    """
    return ('<h1>Plan</h1><p class="lede">What was resolved, and why: the model, the pace, '
            'the machine and the budget. Written here or handed over by an agent, it ends up in the '
            'same place. A little <span class="inline-info">i</span> explains every setting.</p>'
            + scene_card('setup', 'Tune your next experiment.', 'A starting model, a few deliberate choices, and room to explore.')
            + '<div class="setup-grid">'
            + _model_section(c, trainer, note, dataset, source)
            + _training_section(c) + _where_section(c, detected_gpus)
            + _budget_section(c) + _advanced_section(c)
            + '</div><div class="setup-save"><div><strong>Ready for a preflight?</strong>'
            '<p>Save your setup, then check it before training.</p></div>'
            '<button data-fn="save">Save setup <span aria-hidden="true">→</span></button>'
            '<span id="saved" class="note" role="status" aria-live="polite"></span></div>'
            '<div id="preview"></div>')


HELP_SCRIPT = r"""
(() => {
  const buttons = [...document.querySelectorAll('.field-help')];
  let pinned = null;
  const close = button => {
    button.setAttribute('aria-expanded', 'false');
    if (pinned === button) pinned = null;
  };
  const open = button => {
    buttons.filter(other => other !== button).forEach(close);
    button.setAttribute('aria-expanded', 'true');
  };
  buttons.forEach(button => {
    const label = button.parentElement;
    label.addEventListener('mouseenter', () => open(button));
    label.addEventListener('mouseleave', () => {
      if (pinned !== button && document.activeElement !== button) close(button);
    });
    button.addEventListener('focus', () => open(button));
    button.addEventListener('blur', () => close(button));
    button.addEventListener('click', () => {
      if (pinned === button) close(button);
      else { open(button); pinned = button; }
    });
  });
  document.addEventListener('pointerdown', event => {
    if (!event.target.closest('.field-label')) buttons.forEach(close);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') buttons.forEach(close);
  });
})();
"""
