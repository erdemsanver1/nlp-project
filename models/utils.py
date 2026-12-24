"""Shared utilities: logging, seeding, devices, timing, score maths and model sizing."""

from __future__ import annotations

import logging
import os
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from scipy.special import expit

T = TypeVar("T")

# Exceptions raised by Hugging Face loaders when a model is missing or offline.
LOAD_ERRORS: tuple[type[BaseException], ...] = (OSError, ValueError, RuntimeError, ImportError)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a single consistent console format."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


LOGGER = get_logger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS) random generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str = "auto") -> str:
    """Map ``auto`` to the best available accelerator (cuda > mps > cpu)."""
    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def minmax(scores: np.ndarray) -> np.ndarray:
    """Scale scores to [0, 1]; a constant vector maps to zeros."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-12:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return expit(np.asarray(x, dtype=np.float64))


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest scores, best first (ties broken by index)."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.lexsort((part, -scores[part]))]


@contextmanager
def timed(store: dict[str, float], key: str) -> Iterator[None]:
    """Accumulate the wall-clock duration of the ``with`` block into ``store[key]`` (ms)."""
    start = time.perf_counter()
    try:
        yield
    finally:
        store[key] = store.get(key, 0.0) + (time.perf_counter() - start) * 1000.0


def count_parameters(module: torch.nn.Module) -> int:
    """Number of parameters of a PyTorch module."""
    return sum(p.numel() for p in module.parameters())


def directory_size_mb(path: Path) -> float:
    """Total size of the files under ``path`` in MiB (0 if it does not exist)."""
    if not path.exists():
        return 0.0
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(p.stat().st_size for p in files) / 2**20


def load_with_fallback(
    primary: Callable[[], T], fallback: Callable[[], T], component: str
) -> tuple[T, bool]:
    """Try ``primary``; on a model-loading error log it and return ``fallback()``.

    Returns:
        The loaded object and ``True`` if the fallback was used.
    """
    try:
        return primary(), False
    except LOAD_ERRORS as exc:
        LOGGER.warning(
            "%s unavailable (%s: %s); using fallback", component, type(exc).__name__, exc
        )
        return fallback(), True
