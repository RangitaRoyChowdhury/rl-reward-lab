"""
seeding.py

Utilities for deterministic experiment seeding.

Seeds Python's random module, NumPy, and PyTorch (CPU and CUDA)
to improve reproducibility across training and evaluation runs.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """
    Seed all random number generators used by the project.

    Parameters
    ----------
    seed : int
        Random seed for reproducible experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
