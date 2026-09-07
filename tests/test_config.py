"""Config loader: numeric coercion and loud failures."""

from __future__ import annotations

import pytest

from moons_dont_talk.config import ConfigError, load_config


def _write(tmp_path, body: str):
    p = tmp_path / "mdt.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_yaml_exponent_string_is_coerced(tmp_path):
    # YAML 1.1 parses 1.0e9 as a string; the loader must not pass that to a check.
    cfg = load_config(_write(tmp_path, "version: 1\ntrain:\n  command: x\n  learning_rate: 1.0e9\n  max_steps: '250'\n"))
    assert cfg.train.learning_rate == 1.0e9
    assert cfg.train.max_steps == 250


def test_non_numeric_number_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="train.learning_rate must be a number"):
        load_config(_write(tmp_path, "version: 1\ntrain:\n  command: x\n  learning_rate: fast\n"))


def test_unknown_key_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(_write(tmp_path, "version: 1\ntrain:\n  command: x\n  lr: 0.1\n"))


def test_a_job_with_neither_command_nor_trainer_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="command or a trainer"):
        load_config(_write(tmp_path, "version: 1\ntrain:\n  max_steps: 5\n"))


def test_a_trainer_is_enough_without_a_command(tmp_path):
    cfg = load_config(_write(tmp_path, "version: 1\ntrain:\n  trainer: mod:Thing\n  max_steps: 5\n"))
    assert cfg.train.trainer == "mod:Thing"
    assert cfg.train.command is None


def test_a_trainer_must_name_an_attribute(tmp_path):
    with pytest.raises(ConfigError, match="module:attr"):
        load_config(_write(tmp_path, "version: 1\ntrain:\n  trainer: justamodule\n"))


def test_params_are_free_form_and_not_validated(tmp_path):
    cfg = load_config(_write(
        tmp_path,
        "version: 1\ntrain:\n  trainer: mod:Thing\nparams:\n  anything_at_all: 3\n  nested:\n    a: 1\n",
    ))
    assert cfg.params["anything_at_all"] == 3
    assert cfg.params["nested"] == {"a": 1}
