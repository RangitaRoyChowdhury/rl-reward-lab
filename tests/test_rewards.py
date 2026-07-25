from __future__ import annotations

from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest

from rl_reward_lab.rewards import (  # noqa: F401
    ANGULAR_VELOCITY,
    FIRE_MAIN,
    LEG_LEFT,
    LEG_RIGHT,
    NOOP,
    REWARD_REGISTRY,
    VX,
    VY,
    BaselineReward,
    EfficiencyReward,
    HumanPreferenceReward,
    SafetyReward,
    make_reward_wrapper,
)


def make_obs(**overrides: float) -> np.ndarray:
    """Create an 8-dimensional LunarLander observation."""
    obs = np.zeros(8, dtype=np.float32)

    for name, value in overrides.items():
        obs[globals()[name.upper()]] = value

    return obs


@pytest.fixture
def fake_env() -> MagicMock:
    return MagicMock(spec=gym.Env)


def test_baseline_reward_passes_through_unchanged(fake_env: MagicMock) -> None:
    wrapper = BaselineReward(fake_env)
    obs = make_obs()

    assert (
        wrapper.shape(
            obs,
            NOOP,
            base_reward=10.0,
            terminated=False,
            info={},
        )
        == 10.0
    )


def test_safety_reward_penalizes_spin_even_mid_flight(
    fake_env: MagicMock,
) -> None:
    wrapper = SafetyReward(fake_env)

    obs = make_obs(angular_velocity=2.0)

    shaped = wrapper.shape(
        obs,
        NOOP,
        base_reward=0.0,
        terminated=False,
        info={},
    )

    assert shaped < 0.0


def test_safety_reward_adds_impact_penalty_on_hard_landing(
    fake_env: MagicMock,
) -> None:
    wrapper = SafetyReward(fake_env)

    soft = make_obs(
        leg_left=1.0,
        leg_right=1.0,
        vx=0.0,
        vy=0.5,
    )

    hard = make_obs(
        leg_left=1.0,
        leg_right=1.0,
        vx=0.0,
        vy=5.0,
    )

    soft_reward = wrapper.shape(
        soft,
        NOOP,
        base_reward=100.0,
        terminated=True,
        info={},
    )

    hard_reward = wrapper.shape(
        hard,
        NOOP,
        base_reward=100.0,
        terminated=True,
        info={},
    )

    assert hard_reward < soft_reward


def test_safety_reward_no_impact_penalty_without_landing(
    fake_env: MagicMock,
) -> None:
    wrapper = SafetyReward(fake_env)

    obs = make_obs(
        vx=0.0,
        vy=5.0,
    )

    shaped = wrapper.shape(
        obs,
        NOOP,
        base_reward=0.0,
        terminated=True,
        info={},
    )

    assert shaped == 0.0


@pytest.mark.parametrize("action", [NOOP, FIRE_MAIN])
def test_efficiency_reward_penalizes_fuel_use(
    fake_env: MagicMock,
    action: int,
) -> None:
    wrapper = EfficiencyReward(fake_env)

    obs = make_obs()

    shaped = wrapper.shape(
        obs,
        action,
        base_reward=10.0,
        terminated=False,
        info={},
    )

    assert shaped < 10.0

    if action == FIRE_MAIN:
        noop_reward = wrapper.shape(
            obs,
            NOOP,
            base_reward=10.0,
            terminated=False,
            info={},
        )

        assert shaped < noop_reward


def test_human_preference_reward_no_penalty_on_first_step(
    fake_env: MagicMock,
) -> None:
    wrapper = HumanPreferenceReward(fake_env)

    obs = make_obs()

    shaped = wrapper.shape(
        obs,
        FIRE_MAIN,
        base_reward=5.0,
        terminated=False,
        info={},
    )

    assert shaped == 5.0


def test_human_preference_reward_penalizes_action_switch(
    fake_env: MagicMock,
) -> None:
    wrapper = HumanPreferenceReward(fake_env)

    obs = make_obs()

    wrapper._previous_action = NOOP

    switched = wrapper.shape(
        obs,
        FIRE_MAIN,
        base_reward=5.0,
        terminated=False,
        info={},
    )

    wrapper._previous_action = FIRE_MAIN

    repeated = wrapper.shape(
        obs,
        FIRE_MAIN,
        base_reward=5.0,
        terminated=False,
        info={},
    )

    assert switched < 5.0
    assert repeated == 5.0


def test_registry_contains_all_four_versions() -> None:
    assert REWARD_REGISTRY.keys() == {
        "baseline",
        "safety",
        "efficiency",
        "human_preference",
    }


@pytest.mark.parametrize(
    "version, expected_cls",
    [
        ("baseline", BaselineReward),
        ("safety", SafetyReward),
        ("efficiency", EfficiencyReward),
        ("human_preference", HumanPreferenceReward),
    ],
)
def test_make_reward_wrapper_returns_correct_type(
    fake_env: MagicMock,
    version: str,
    expected_cls,
) -> None:
    wrapper = make_reward_wrapper(fake_env, version)

    assert isinstance(wrapper, expected_cls)


def test_make_reward_wrapper_rejects_unknown_version(
    fake_env: MagicMock,
) -> None:
    with pytest.raises(ValueError, match="Unknown reward version"):
        make_reward_wrapper(fake_env, "not_a_real_version")


def test_safety_reward_integrates_with_real_environment() -> None:
    """Smoke test using the real LunarLander environment."""

    env = make_reward_wrapper(
        gym.make("LunarLander-v3"),
        "safety",
    )

    _observation, _ = env.reset(seed=0)

    _, reward, _, _, info = env.step(
    env.action_space.sample()
    )

    env.close()

    assert isinstance(reward, (float, np.floating))
    assert "reward_base" in info
    assert "reward_shaped" in info