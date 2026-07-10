# Reward Engineering

## Overview

This document describes the reward engineering methodology used throughout this project.

The objective is to measure how different reward specifications influence policy learning while keeping every other component of the reinforcement learning pipeline constant. Every experiment uses the same environment, learning algorithm, network architecture, optimizer, hyperparameters, training budget, random seeds, and evaluation protocol. The reward function is the only experimental variable.

This controlled design isolates the effect of reward engineering on learned behavior and enables meaningful comparison across multiple reward formulations.

---

## Why Reward Engineering Matters

In reinforcement learning, the reward function defines the optimization objective.

Unlike supervised learning, where labeled data specifies the desired output, reinforcement learning agents optimize only the scalar reward signal provided by the environment. If that reward does not accurately represent the intended behavior, the agent will still optimize it successfully—even if the resulting policy behaves in undesirable ways.

This phenomenon is commonly referred to as **reward misspecification** or **reward hacking** and represents one of the primary engineering challenges in modern reinforcement learning, particularly in robotics and Physical AI.

Rather than treating reward shaping as a minor implementation detail, this project studies it as the primary experimental variable.

---

# Experimental Design

Every reward variant is trained under identical conditions.

| Component | Configuration |
|-----------|---------------|
| Environment | LunarLander-v3 |
| Algorithm | PPO |
| Implementation | Stable-Baselines3 |
| Policy | MlpPolicy |
| Training Budget | 300,000 timesteps |
| Evaluation | 20 deterministic evaluation episodes |
| Random Seeds | Fixed training and evaluation seeds |
| Hyperparameters | Identical across all experiments |

All experiments are configuration-driven through YAML files. Each configuration shares the same training parameters, with `reward_version` being the only field that changes between experiments. This guarantees that performance differences originate from reward design rather than implementation differences.

---

# Reward Engineering Pipeline

```text
Environment
      │
      ▼
Base Environment Reward
      │
      ▼
Reward Wrapper
      │
      ▼
Shaped Reward
      │
      ▼
PPO Training
      │
      ▼
Policy Update
```

Each reward wrapper receives the environment reward, applies task-specific shaping, and returns a modified reward while preserving the original reward for logging and analysis.

---

# Reward Variants

## 1. Baseline

### Objective

Use the environment's native reward without modification.

### Design

The baseline wrapper simply forwards the environment reward unchanged.

```text
R' = R
```

### Expected Outcome

The baseline establishes the reference performance against which every reward-shaping strategy is evaluated.

---

## 2. Safety

### Motivation

Many robotic systems prioritize stable, predictable behavior over maximizing raw task performance.

For LunarLander, excessive rotation and high-impact landings represent undesirable behaviors that should be discouraged even when the landing is technically successful.

### Design

The Safety reward introduces additional penalties for unstable flight and unsafe landings.

```text
R' = R − P_spin − P_impact
```

where

- **P_spin** penalizes excessive angular velocity.
- **P_impact** penalizes hard landings above a predefined impact-speed threshold.

### Expected Outcome

The expected behavior was:

- Reduced rotational instability
- Softer landings
- Lower performance variance
- A possible reduction in average reward due to the additional constraints

---

## 3. Efficiency

### Motivation

Real-world robotic systems operate under energy and time constraints.

A policy that completes a task while consuming unnecessary fuel or taking excessive time is often undesirable in practical deployment.

### Design

The Efficiency reward penalizes both engine usage and episode duration.

```text
R' = R − P_fuel − P_time
```

Engine actions incur action-dependent penalties while every timestep receives a small time penalty to discourage unnecessarily long trajectories.

### Expected Outcome

The expected policy characteristics were:

- Reduced fuel consumption
- Shorter trajectories
- Improved task efficiency
- A possible reduction in landing precision

---

## 4. Human Preference

### Motivation

Human operators generally perceive smooth control as preferable to rapidly oscillating behavior.

Frequent action switching may produce visually unstable or mechanically undesirable trajectories despite achieving the task objective.

### Design

This reward introduces a penalty whenever consecutive actions differ.

```text
R' = R − P_switch
```

The first action of each episode is excluded because no previous action exists.

### Expected Outcome

The intended behavior was:

- Smoother control
- Fewer unnecessary action changes
- More natural trajectories

Unlike the other reward variants, this shaping term attempts to encode qualitative human preferences rather than physical constraints.

---

# Experimental Results

All experiments were trained for **300,000 timesteps** and evaluated over **20 deterministic episodes**.

| Reward Variant | Mean | Std | Min | Max |
|----------------|-----:|----:|----:|----:|
| Baseline | 135.34 | 117.58 | -107.30 | 236.07 |
| Safety | 134.20 | 77.09 | -86.48 | 209.75 |
| Efficiency | **139.72** | 79.53 | -78.34 | 215.77 |
| Human Preference | 24.98 | 106.69 | -137.50 | 161.25 |

---

# Analysis

## Safety

Safety achieved nearly the same average reward as the baseline while substantially reducing performance variance.

This indicates that discouraging unstable flight behavior produced a more consistent policy without significantly reducing task performance.

## Efficiency

Efficiency achieved the highest average reward among the evaluated reward functions.

The additional fuel and time penalties appear to reinforce the environment's existing objective rather than competing with it, resulting in improved overall performance.

## Human Preference

Human Preference produced significantly lower average reward than every other reward variant.

The action-switch penalty discouraged rapid corrective maneuvers required during landing, causing the learned policy to prioritize smoothness over task completion.

Rather than indicating a failure of PPO, this result demonstrates reward misspecification: the optimization algorithm successfully learned the specified objective, but the objective itself conflicted with the desired behavior.

This illustrates one of the central challenges of reward engineering—small changes to the reward specification can fundamentally alter the learned policy.

---

# Engineering Lessons

### Reward shaping should be minimal

Additional reward terms should encode only the behavior missing from the original objective.

### Reward terms must complement the task

Shaping rewards that compete with the environment's objective may degrade performance despite successful optimization.

### Reward functions are engineering hypotheses

Each reward formulation represents an assumption about the desired behavior and should be validated experimentally rather than accepted intuitively.

### Controlled experimentation is essential

Meaningful comparison requires identical environments, algorithms, hyperparameters, seeds, and evaluation procedures. Configuration-driven experiments help guarantee reproducibility.

---

# Future Work

Potential extensions include:

- Multi-seed statistical evaluation
- Automated reward-weight optimization
- Preference-based reward learning
- Inverse reinforcement learning
- Continuous-control environments
- Isaac Lab robot-learning benchmarks
- Learned reward models derived from human feedback

---

# Implementation

The reward implementations are located in:

```text
src/rl_reward_lab/rewards.py
```

Experiment configurations are located in:

```text
configs/
```

The implementation follows a modular wrapper architecture, making new reward formulations easy to add while preserving a consistent training pipeline.

---

# References

1. Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction (2nd Edition).*
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. *Proximal Policy Optimization Algorithms.*
3. Christiano, P. F., et al. *Deep Reinforcement Learning from Human Preferences.*
4. Stable-Baselines3 Documentation.
5. Gymnasium Documentation.