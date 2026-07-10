from __future__ import annotations
from rl_reward_lab.seeding import set_global_seed

import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from rl_reward_lab.config import ExperimentConfig, load_config
from rl_reward_lab.rewards import make_reward_wrapper


from stable_baselines3.common.vec_env import VecEnv

def build_env(config: ExperimentConfig) -> VecEnv:
    """
    Create the training environment with the configured reward wrapper.
    """
    return make_vec_env(
        env_id=config.env_name,
        n_envs=1,
        seed=config.seed,
        wrapper_class=lambda env: make_reward_wrapper(
            env,
            config.reward_version,
        ),
    )


def train(config: ExperimentConfig) -> None:
    """
    Train a PPO agent and save the trained model.
    """
    set_global_seed(config.seed)

    config.run_dir.mkdir(parents=True, exist_ok=True)

    env = build_env(config)
    
    if config.algorithm.lower() != "ppo":
        raise ValueError(f"Unsupported algorithm: {config.algorithm}")

    model = PPO(
        policy="MlpPolicy",
        env=env,
        seed=config.seed,
        verbose=1,
        tensorboard_log="experiments/tensorboard",
        )
    
    from rl_reward_lab.callbacks import build_callbacks
    
    model.learn(
        total_timesteps=config.total_timesteps,
        progress_bar=True,
        tb_log_name=config.experiment_name,
        callback=build_callbacks(config),
        )

    model.save(config.model_path)

    env.close()

    print("\n" + "=" * 70)
    print("Training completed successfully.")
    print(f"Experiment : {config.experiment_name}")
    print(f"Reward      : {config.reward_version}")
    print(f"Model Saved : {config.model_path.resolve()}")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train a PPO agent using reward engineering."
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to an experiment configuration file.",
    )

    return parser.parse_args()


def main() -> None:
    """Program entry point."""
    args = parse_args()
    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()