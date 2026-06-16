"""Reproducibility controls and logging helpers."""
from __future__ import annotations

import logging
import os
import random
import sys
from typing import Optional

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed all relevant RNGs for reproducibility.

    Parameters
    ----------
    seed:
        Master seed applied to ``random``, ``numpy`` and ``torch``.
    deterministic:
        If True, force cuDNN into deterministic mode and disable benchmarking.
        This makes results bit-reproducible at a small speed cost.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Opt-in deterministic algorithms where available.
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:  # torch is optional for pure-metric usage
        pass


def get_logger(
    name: str = "dah_gcn",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a console (and optional file) logger with a clean format."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s | %(message)s", datefmt="%H:%M:%S"
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        fileh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fileh.setFormatter(fmt)
        logger.addHandler(fileh)

    return logger
