from __future__ import annotations
from rl_reward_lab.seeding import set_global_seed
from rl_reward_lab.failure_analysis import find_anomalous_episodes, summarize

import argparse
from dataclasses import dataclass

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from rl_reward_lab.config import ExperimentConfig, load_config
from rl_reward_lab.rewards import make_reward_wrapper


@dataclass(frozen=True)
class EvaluationResult:
    """Summary statistics from policy evaluation."""

    episode_rewards: list[float]

    @property
    def mean_reward(self) -> float:
        return float(np.mean(self.episode_rewards))

    @property
    def std_reward(self) -> float:
        return float(np.std(self.episode_rewards))

    @property
    def min_reward(self) -> float:
        return float(np.min(self.episode_rewards))

    @property
    def max_reward(self) -> float:
        return float(np.max(self.episode_rewards))


def build_env(config: ExperimentConfig):
    """Create the evaluation environment."""
    return make_vec_env(
        env_id=config.env_name,
        n_envs=1,
        seed=config.eval_seed,
        wrapper_class=lambda env: make_reward_wrapper(
            env,
            config.reward_version,
        ),
    )


def load_model(config: ExperimentConfig) -> PPO:
    """Load a trained PPO checkpoint."""
    if not config.model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {config.model_path.resolve()}\n"
            "Run the training pipeline before evaluation."
        )

    return PPO.load(config.model_path)


def evaluate(
    model: PPO,
    config: ExperimentConfig,
) -> EvaluationResult:
    """Evaluate the trained policy."""
    env = build_env(config)

    episode_rewards: list[float] = []

    for episode in range(config.n_eval_episodes):
        observation = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action, _ = model.predict(
                observation,
                deterministic=config.deterministic_eval,
            )

            observation, reward, done, _ = env.step(action)
            total_reward += float(reward[0])

        episode_rewards.append(total_reward)

        print(
            f"Episode {episode + 1:>2}/{config.n_eval_episodes} "
            f"| Reward: {total_reward:8.2f}"
        )

    env.close()

    return EvaluationResult(episode_rewards)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO agent."
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to an experiment configuration file.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)

    model = load_model(config)

    result = evaluate(model, config)
    anomalies = find_anomalous_episodes(result)
    print()
    print(summarize(anomalies))

    print("\n" + "=" * 70)
    print("Evaluation completed successfully.")
    print(f"Experiment : {config.experiment_name}")
    print(f"Reward      : {config.reward_version}")
    print(f"Episodes    : {config.n_eval_episodes}")
    print(f"Mean Reward : {result.mean_reward:.2f}")
    print(f"Std Reward  : {result.std_reward:.2f}")
    print(f"Min Reward  : {result.min_reward:.2f}")
    print(f"Max Reward  : {result.max_reward:.2f}")
    print("=" * 70)


if __name__ == "__main__":
    main()