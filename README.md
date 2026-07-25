# RL Reward Engineering Lab
[![CI](https://github.com/RangitaRoyChowdhury/rl-reward-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/RangitaRoyChowdhury/rl-reward-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Stable--Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-orange)
![License](https://img.shields.io/badge/License-MIT-green)


**Comparing four reward-shaping strategies for PPO on LunarLander-v3 to study how reward design influences learned behavior.**

<p align="center">
  <img src="docs/images/demo.gif" alt="LunarLander PPO Demo" width="800">
</p>

---

## Project Overview

This project trains **Stable-Baselines3 PPO** agents on LunarLander-v3 under four different reward functions while keeping the environment, algorithm, hyperparameters, and training budget fixed. The goal is to isolate the effect of reward design on policy behavior.

Rather than treating reward shaping as a minor implementation detail, this project studies it as the primary engineering problem in reinforcement learning. Small changes to the reward specification can produce significantly different learned behaviors—even when every other component of the training pipeline remains unchanged.

![Architecture](docs/images/architecture.png)

---

## Motivation

Many introductory reinforcement learning projects stop once the reward curve increases. That demonstrates the algorithm is learning, but not necessarily that it is learning the intended behavior.

In robotics and Physical AI, the reward function effectively defines the task. A poorly designed reward can produce **reward hacking**, where an agent maximizes the numerical objective while violating the designer's real intent.

This project investigates that problem by:

- implementing four independent reward functions
- training each under identical conditions
- logging both base and shaped rewards
- comparing learned behavior through controlled experiments
- reporting both positive and negative results

---

## Features

- Four modular reward wrappers (`baseline`, `safety`, `efficiency`, `human_preference`)
- Configuration-driven experiments using YAML
- Deterministic training and evaluation with reproducible seeding
- Separate logging of environment reward and shaped reward
- Unit-tested reward logic with integration testing
- Modular project structure designed for experimentation

---

## Tech Stack

- Python
- Gymnasium
- Stable-Baselines3
- PyTorch
- NumPy
- PyYAML
- PyTest
- TensorBoard

---

## Repository Structure

```text
rl-reward-lab/
├── configs/
│   ├── base.yaml
│   ├── reward_v1_baseline.yaml
│   ├── reward_v2_safety.yaml
│   ├── reward_v3_efficiency.yaml
│   └── reward_v4_human_preference.yaml
├── docs/
│   ├── reward_engineering.md
│   └── images/
│       ├── architecture.png
│       ├── demo.gif
│       ├── reward_comparison.png
│       └── training_curves.png
├── src/
│   └── rl_reward_lab/
│       ├── __init__.py
│       ├── callbacks.py
│       ├── config.py
│       ├── evaluate.py
│       ├── failure_analysis.py
│       ├── logging_setup.py
│       ├── record_video.py
│       ├── rewards.py
│       ├── seeding.py
│       └── train.py
├── tests/
│   ├── test_config.py
│   ├── test_environments.py
│   └── test_rewards.py
├── .gitignore
├── LICENSE
├── Makefile
├── pyproject.toml
└── README.md
```
---

## Installation

```bash
git clone https://github.com/RangitaRoyChowdhury/rl-reward-lab.git

cd rl-reward-lab

pip install -e ".[dev]"
```

Install experiment tracking dependencies if required:

```bash
pip install -e ".[dev,tracking]"
```

---

## Quick Start

### Train a model

```bash
python -m rl_reward_lab.train --config configs/reward_v1_baseline.yaml
```

### Evaluate a trained model

```bash
python -m rl_reward_lab.evaluate --config configs/reward_v1_baseline.yaml
```

To compare reward functions, simply change the configuration file:

```bash
configs/reward_v1_baseline.yaml
configs/reward_v2_safety.yaml
configs/reward_v3_efficiency.yaml
configs/reward_v4_human_preference.yaml
```

---

## Reward Variants

| Reward | Design | Expected Effect |
|---------|--------|-----------------|
| **Baseline** | Original environment reward | Reference implementation |
| **Safety** | Penalizes excessive angular velocity and hard landings | Safer, lower-variance policies |
| **Efficiency** | Penalizes fuel consumption and episode duration | Faster, more fuel-efficient trajectories |
| **Human Preference** | Penalizes excessive action switching | Smoother control behavior |

See [`docs/reward_engineering.md`](docs/reward_engineering.md) for implementation details and design rationale.

---

## Experimental Results

### Training Configuration

- Algorithm: PPO
- Environment: LunarLander-v3
- Training Budget: 300k timesteps
- Evaluation: 20 deterministic episodes
- Hyperparameters: identical across all reward variants

| Reward Variant | Mean | Std | Min | Max |
| --- | --- | --- | --- | --- |
| Baseline | 135.34 | 117.58 | -107.30 | 236.07 |
| Safety | 134.20 | 77.09 | -86.48 | 209.75 |
| Efficiency | **139.72** | 79.53 | -78.34 | 215.77 |
| Human Preference | 24.98 | 106.69 | -137.50 | 161.25 |

These experiments isolate the effect of reward design by keeping the environment, algorithm (PPO), hyperparameters, random seed, and training budget fixed across all runs.

![Reward Comparison](docs/images/reward_comparison.png)

![Training Curves](docs/images/training_curves.png)

### Discussion

**Safety** maintained nearly the same average reward as the baseline while reducing variance substantially, suggesting that penalizing unstable landings encourages more consistent policies without significantly sacrificing performance.

**Efficiency** achieved the highest average reward, indicating that moderate penalties for fuel usage and episode duration can reinforce behaviors already aligned with the environment's objective.

**Human Preference** produced the weakest performance. Penalizing every action switch conflicted with the control strategy required for precise landings, demonstrating a classic example of reward misspecification. Rather than representing a training failure, this illustrates how an incorrectly specified objective can lead an RL agent to optimize the wrong behavior.

---

## Future Work

- Multi-seed statistical evaluation
- Continuous-control benchmarks (e.g. BipedalWalker)
- Isaac Lab experiments for robot learning
- Preference-based reward learning
- Offline RL comparison

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.