"""
test_config.py

Unit tests for config.py: base/override merging, computed properties
(run_dir, model_path), and validation failure modes (missing config
file, missing required field, invalid reward_version).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rl_reward_lab.config import ExperimentConfig, load_config

VALID_BASE = {
    "experiment_name": "baseline_run",
    "reward_version": "baseline",
    "env_name": "LunarLander-v3",
    "seed": 42,
    "algorithm": "PPO",
    "total_timesteps": 300_000,
    "n_eval_episodes": 20,
    "eval_seed": 123,
    "deterministic_eval": True,
    "experiments_dir": "experiments",
}


def write_yaml(path: Path, data: dict) -> None:
    """Write a YAML configuration file."""
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file)


@pytest.fixture
def make_config_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Factory fixture that creates a temporary base configuration and
    override configuration, then redirects config.py to use them.
    """

    def _make(base: dict, override: dict) -> Path:
        config_dir = tmp_path / "configs"
        config_dir.mkdir(exist_ok=True)

        base_path = config_dir / "base.yaml"
        override_path = config_dir / "override.yaml"

        write_yaml(base_path, base)
        write_yaml(override_path, override)

        monkeypatch.setattr(
            "rl_reward_lab.config.BASE_CONFIG_PATH",
            base_path,
        )

        return override_path

    return _make


@pytest.fixture
def config_files(make_config_pair):
    """Valid base configuration with a safety override."""
    return make_config_pair(
        VALID_BASE,
        {
            "experiment_name": "safety_run",
            "reward_version": "safety",
        },
    )


def test_load_config_returns_experiment_config(
    config_files: Path,
) -> None:
    """Configuration loads successfully."""

    config = load_config(config_files)

    assert isinstance(config, ExperimentConfig)
    assert config.experiment_name == "safety_run"
    assert config.reward_version == "safety"
    assert config.env_name == "LunarLander-v3"
    assert config.seed == 42


def test_override_fields_win_over_base(
    config_files: Path,
) -> None:
    """Override values should take precedence over base values."""

    config = load_config(config_files)

    assert config.reward_version == "safety"
    assert config.total_timesteps == 300_000


def test_run_dir_property(
    config_files: Path,
) -> None:
    """run_dir should be computed correctly."""

    config = load_config(config_files)

    assert config.run_dir == Path("experiments") / "safety_run"


def test_model_path_property(
    config_files: Path,
) -> None:
    """model_path should point inside the run directory."""

    config = load_config(config_files)

    assert (
        config.model_path
        == Path("experiments") / "safety_run" / "model.zip"
    )


def test_invalid_reward_version_raises_error(
    make_config_pair,
) -> None:
    """Unknown reward versions should fail validation."""

    override_path = make_config_pair(
        VALID_BASE,
        {
            "reward_version": "invalid_reward",
        },
    )

    with pytest.raises(
        ValueError,
        match="Invalid reward_version",
    ):
        load_config(override_path)


def test_missing_required_field_raises_error(
    make_config_pair,
) -> None:
    """Missing required fields should fail validation."""

    incomplete_base = {
        "reward_version": "baseline",
    }

    override_path = make_config_pair(
        incomplete_base,
        {},
    )

    with pytest.raises(
        ValueError,
        match="missing required field",
    ):
        load_config(override_path)


def test_missing_config_file_raises_file_not_found(
    config_files: Path,
) -> None:
    """A nonexistent configuration file should raise FileNotFoundError."""

    missing_path = config_files.parent / "does_not_exist.yaml"

    with pytest.raises(
        FileNotFoundError,
        match="Configuration file not found",
    ):
        load_config(missing_path)