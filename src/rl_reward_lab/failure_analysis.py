"""
failure_analysis.py

Utilities for identifying anomalous evaluation episodes.

Aggregate metrics such as mean reward can hide rare but important
failure cases. This module flags unusually poor evaluation episodes
using z-score analysis so they can be inspected individually.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rl_reward_lab.evaluate import EvaluationResult


@dataclass(frozen=True)
class AnomalousEpisode:
    """
    Represents an unusually poor evaluation episode.
    """

    episode_index: int
    reward: float
    z_score: float


def find_anomalous_episodes(
    result: "EvaluationResult",
    z_threshold: float = 1.5,
) -> list[AnomalousEpisode]:
    """
    Identify evaluation episodes whose reward falls more than
    `z_threshold` standard deviations below the run mean.

    Parameters
    ----------
    result : EvaluationResult
        Evaluation output.

    z_threshold : float, default=1.5
        Minimum negative z-score required for an episode to be
        considered anomalous.

    Returns
    -------
    list[AnomalousEpisode]
        List of anomalous episodes.
    """
    rewards = np.asarray(result.episode_rewards, dtype=float)

    std = rewards.std()

    if np.isclose(std, 0.0):
        return []

    mean = rewards.mean()
    z_scores = (rewards - mean) / std

    return [
        AnomalousEpisode(
            episode_index=index,
            reward=float(reward),
            z_score=float(z_score),
        )
        for index, (reward, z_score) in enumerate(zip(rewards, z_scores))
        if z_score < -z_threshold
    ]


def summarize(anomalies: list[AnomalousEpisode]) -> str:
    """
    Generate a human-readable summary of anomalous episodes.
    """
    if not anomalies:
        return "No anomalous episodes detected."

    lines = [
        f"{len(anomalies)} anomalous episode(s) detected:"
    ]

    lines.extend(
        f"  Episode {episode.episode_index:2d} | "
        f"Reward {episode.reward:8.2f} | "
        f"z = {episode.z_score:.2f}"
        for episode in anomalies
    )

    return "\n".join(lines)