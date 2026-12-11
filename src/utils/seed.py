"""Deterministic random seed control across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic_cudnn: bool = False) -> None:
    """Seed Python `random`, `numpy`, and `torch` (CPU + CUDA) for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Enable fast cuDNN autotuner during fixed-patch (128x128) L4 GPU training.
        torch.backends.cudnn.benchmark = True
