"""Compact NumPy / PyTorch actor-critic for the Unified Multi-Task Closed-Loop PPO Policy."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def forward_np(obs: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Fast CPU NumPy forward pass for inference and multiprocessing MuJoCo rollouts."""
    x = (obs - weights["obs_mean"]) / weights["obs_std"]
    x = np.clip(x, -6.0, 6.0)
    h = np.tanh(x @ weights["w1"] + weights["b1"])
    h = np.tanh(h @ weights["w2"] + weights["b2"])
    return h @ weights["w3"] + weights["b3"]


def make_policy_fn(weights: dict[str, np.ndarray], deterministic: bool = True, rng=None):
    """Return a callable `obs -> tanh(action)` (and raw action if stochastic)."""
    if deterministic:
        return lambda obs: np.tanh(forward_np(obs, weights)).astype(np.float32)

    std = weights["log_std"]
    std = np.exp(std).astype(np.float32)

    def stochastic(obs: np.ndarray) -> np.ndarray:
        mu = forward_np(obs, weights)
        raw = mu + std * rng.standard_normal(mu.shape).astype(np.float32)
        return np.tanh(raw).astype(np.float32)

    return stochastic


def save_policy(path: Path, weights: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **weights)
    tmp.replace(path)


def load_policy(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}

