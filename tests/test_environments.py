from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

ENV_NAME = "LunarLander-v3"


@pytest.fixture
def env() -> gym.Env:  # type: ignore
    """Create and tear down a fresh environment instance per test."""
    environment = gym.make(ENV_NAME)
    yield environment
    environment.close()


def test_environment_creates_with_expected_spaces(env: gym.Env) -> None:
    """The environment must expose well-formed observation/action spaces."""
    assert env.observation_space.shape == (8,)
    assert env.action_space.n == 4


def test_reset_returns_valid_observation(env: gym.Env) -> None:
    """reset() must return an observation matching the declared space."""
    observation, _ = env.reset(seed=0)

    assert isinstance(observation, np.ndarray)
    assert observation.shape == env.observation_space.shape


def test_random_episode_runs_to_completion(env: gym.Env) -> None:
    """
    A full random-action episode must run without error and terminate
    or truncate within a bounded number of steps.
    """
    observation, _ = env.reset(seed=0)

    total_reward = 0.0
    step_count = 0
    max_steps = 1000  # upper bound; LunarLander truncates well before this

    terminated = False
    truncated = False

    while not (terminated or truncated) and step_count < max_steps:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        step_count += 1

    assert step_count > 0
    assert step_count < max_steps, "episode did not terminate/truncate as expected"
    assert observation.shape == env.observation_space.shape
