"""
Reward wrappers for the LunarLander reward engineering experiments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np

# Observation indices
X = 0
Y = 1
VX = 2
VY = 3
ANGLE = 4
ANGULAR_VELOCITY = 5
LEG_LEFT = 6
LEG_RIGHT = 7

# Actions
NOOP = 0
FIRE_LEFT = 1
FIRE_MAIN = 2
FIRE_RIGHT = 3

ACTION_FUEL_COST = {
    NOOP: 0.00,
    FIRE_LEFT: 0.03,
    FIRE_MAIN: 0.30,
    FIRE_RIGHT: 0.03,
}


class BaseRewardWrapper(gym.Wrapper, ABC):
    """Base class for all reward wrappers."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._previous_action: int | None = None

    def reset(self, **kwargs: Any):
        self._previous_action = None
        return self.env.reset(**kwargs)

    def step(self, action: int):
        observation, reward, terminated, truncated, info = self.env.step(action)

        shaped_reward = self.shape(
            observation=observation,
            action=action,
            base_reward=float(reward),
            terminated=terminated,
            info=info,
        )

        info["reward_base"] = float(reward)
        info["reward_shaped"] = shaped_reward

        self._previous_action = action

        return observation, shaped_reward, terminated, truncated, info

    @abstractmethod
    def shape(
        self,
        observation: np.ndarray,
        action: int,
        base_reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> float:
        """Return the shaped reward."""


class BaselineReward(BaseRewardWrapper):
    """Return the environment reward unchanged."""

    def shape(
        self,
        observation: np.ndarray,
        action: int,
        base_reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> float:
        return base_reward


class SafetyReward(BaseRewardWrapper):
    """Penalize unstable landings and excessive spinning."""

    HARD_LANDING_SPEED = 1.5
    IMPACT_PENALTY = 20.0
    SPIN_PENALTY = 0.5

    def shape(
        self,
        observation: np.ndarray,
        action: int,
        base_reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> float:

        penalty = self.SPIN_PENALTY * abs(observation[ANGULAR_VELOCITY])

        landed = (
            terminated
            and bool(observation[LEG_LEFT])
            and bool(observation[LEG_RIGHT])
        )

        if landed:
            landing_speed = np.hypot(
                observation[VX],
                observation[VY],
            )

            penalty += self.IMPACT_PENALTY * max(
                0.0,
                landing_speed - self.HARD_LANDING_SPEED,
            )

        return base_reward - penalty


class EfficiencyReward(BaseRewardWrapper):
    """Penalize fuel usage and slow completion."""

    FUEL_WEIGHT = 1.0
    TIME_PENALTY = 0.05

    def shape(
        self,
        observation: np.ndarray,
        action: int,
        base_reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> float:

        fuel_penalty = self.FUEL_WEIGHT * ACTION_FUEL_COST.get(action, 0.0)

        return base_reward - fuel_penalty - self.TIME_PENALTY


class HumanPreferenceReward(BaseRewardWrapper):
    """Encourage smoother control."""

    SWITCH_PENALTY = 0.3

    def shape(
        self,
        observation: np.ndarray,
        action: int,
        base_reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> float:

        switched = (
            self._previous_action is not None
            and action != self._previous_action
        )

        penalty = self.SWITCH_PENALTY if switched else 0.0

        return base_reward - penalty


REWARD_REGISTRY: dict[str, type[BaseRewardWrapper]] = {
    "baseline": BaselineReward,
    "safety": SafetyReward,
    "efficiency": EfficiencyReward,
    "human_preference": HumanPreferenceReward,
}


def make_reward_wrapper(
    env: gym.Env,
    reward_version: str,
) -> BaseRewardWrapper:
    """Return the requested reward wrapper."""

    try:
        wrapper = REWARD_REGISTRY[reward_version]
    except KeyError as exc:
        raise ValueError(
            f"Unknown reward version '{reward_version}'. "
            f"Available versions: {', '.join(REWARD_REGISTRY)}"
        ) from exc

    return wrapper(env)