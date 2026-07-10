from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

BASE_CONFIG_PATH = Path("configs/base.yaml")

VALID_REWARD_VERSIONS = {
    "baseline",
    "safety",
    "efficiency",
    "human_preference",
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a single experiment."""

    experiment_name: str
    reward_version: str

    env_name: str
    seed: int

    algorithm: str
    total_timesteps: int

    n_eval_episodes: int
    eval_seed: int
    deterministic_eval: bool

    experiments_dir: Path

    @property
    def run_dir(self) -> Path:
        """Directory where all outputs for this experiment are stored."""
        return self.experiments_dir / self.experiment_name

    @property
    def model_path(self) -> Path:
        """Location of the trained model checkpoint."""
        return self.run_dir / "model.zip"


def load_config(config_path: str | Path) -> ExperimentConfig:
    """
    Load a complete experiment configuration.

    Parameters
    ----------
    config_path
        Path to a reward-specific YAML configuration.

    Returns
    -------
    ExperimentConfig
        Fully validated configuration object.
    """
    config_path = Path(config_path)

    base_config = _read_yaml(BASE_CONFIG_PATH)
    override_config = _read_yaml(config_path)

    merged_config = {**base_config, **override_config}

    _validate_config(merged_config, config_path)

    return ExperimentConfig(
        experiment_name=merged_config["experiment_name"],
        reward_version=merged_config["reward_version"],
        env_name=merged_config["env_name"],
        seed=int(merged_config["seed"]),
        algorithm=merged_config["algorithm"],
        total_timesteps=int(merged_config["total_timesteps"]),
        n_eval_episodes=int(merged_config["n_eval_episodes"]),
        eval_seed=int(merged_config["eval_seed"]),
        deterministic_eval=bool(merged_config["deterministic_eval"]),
        experiments_dir=Path(merged_config["experiments_dir"]),
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its contents."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    return data or {}


def _validate_config(config: dict[str, Any], source: Path) -> None:
    """Validate configuration contents."""

    required_fields = {
        "experiment_name",
        "reward_version",
        "env_name",
        "seed",
        "algorithm",
        "total_timesteps",
        "n_eval_episodes",
        "eval_seed",
        "deterministic_eval",
        "experiments_dir",
    }

    missing_fields = required_fields - config.keys()

    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(
            f"{source.name} is missing required field(s): {missing}"
        )

    reward_version = config["reward_version"]

    if reward_version not in VALID_REWARD_VERSIONS:
        valid = ", ".join(sorted(VALID_REWARD_VERSIONS))
        raise ValueError(
            f"Invalid reward_version '{reward_version}'. "
            f"Expected one of: {valid}"
        )