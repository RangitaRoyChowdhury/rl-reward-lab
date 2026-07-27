from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)

from rl_reward_lab.config import ExperimentConfig


class RewardComponentCallback(BaseCallback):
    """Logs mean reward_base vs. reward_shaped once per rollout."""

    def __init__(self) -> None:
        super().__init__()
        self._base: list[float] = []
        self._shaped: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "reward_base" in info:
                self._base.append(info["reward_base"])
                self._shaped.append(info["reward_shaped"])
        return True

    def _on_rollout_end(self) -> None:
        if self._base:
            self.logger.record("reward/base_mean", float(np.mean(self._base)))
            self.logger.record("reward/shaped_mean", float(np.mean(self._shaped)))
            self._base.clear()
            self._shaped.clear()


def build_callbacks(cfg: ExperimentConfig) -> CallbackList:
    """Checkpointing (SB3 built-in) + reward-component logging."""
    checkpoint = CheckpointCallback(
        save_freq=max(cfg.total_timesteps // 5, 1),
        save_path=str(cfg.run_dir / "checkpoints"),
        name_prefix=cfg.experiment_name,
    )
    return CallbackList([checkpoint, RewardComponentCallback()])
