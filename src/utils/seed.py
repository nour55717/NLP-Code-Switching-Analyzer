"""Reproducibility helpers: deterministic seeding across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix all random number generators for reproducible experiments.

    Args:
        seed: Integer seed applied to ``random``, ``numpy``, ``torch``, and CUDA.
        deterministic: If True, configures cuDNN for deterministic algorithms
            (may slightly reduce throughput on GPU, but guarantees repeatable runs).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cuDNN deterministic flags prevent non-deterministic convolution/attention kernels.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
