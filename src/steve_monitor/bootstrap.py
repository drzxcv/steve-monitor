"""World-level bootstrap over test worlds (D10).

The unit of resampling is the world: a resampled world brings both of its task trials, so
the CIs respect that the two trials of a world are not independent. All models use the same
resampled worlds, which makes the CNN - XGB difference a paired comparison. A model's
statistic in each replicate is its macro F1 averaged over its training seeds.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from steve_monitor.metrics import counts, f1_from_counts


def world_counts(y, yhat, index: np.ndarray, worlds: Sequence[int], task_names: Sequence[str]) -> np.ndarray:
    """[n_worlds, n_tasks, 3] (tp, fp, fn) per world and task."""
    out = np.zeros((len(worlds), len(task_names), 3), dtype=np.int64)
    pos = {w: i for i, w in enumerate(worlds)}
    for (seed, task) in {(int(s), str(t)) for s, t in zip(index["seed"], index["task"])}:
        rows = (index["seed"] == seed) & (index["task"] == task)
        out[pos[seed], list(task_names).index(task)] = counts(y[rows], yhat[rows])
    return out


def resample_worlds(n_worlds: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """[n_boot, n_worlds] multiplicities: how often each world appears in each replicate."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_worlds, size=(n_boot, n_worlds))
    return np.stack([np.bincount(row, minlength=n_worlds) for row in draws])


def macro_f1_replicates(seed_counts: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """[n_boot] macro F1 per replicate, averaged over training seeds. seed_counts: one world_counts per seed."""
    per_seed = [f1_from_counts(np.einsum("bw,wkc->bkc", weights, c)).mean(axis=1) for c in seed_counts]
    return np.mean(per_seed, axis=0)


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def paired_difference(counts_a: Sequence[np.ndarray], counts_b: Sequence[np.ndarray],
                      weights: np.ndarray, level: float = 0.95) -> dict:
    """Bootstrap of macro-F1(a) - macro-F1(b) on shared world resamples."""
    diff = macro_f1_replicates(counts_a, weights) - macro_f1_replicates(counts_b, weights)
    point = float(np.mean([f1_from_counts(c.sum(0)).mean() for c in counts_a])
                  - np.mean([f1_from_counts(c.sum(0)).mean() for c in counts_b]))
    lo, hi = ci(diff, level)
    return {"diff": point, "ci": [lo, hi], "p_le_0": float(np.mean(diff <= 0)), "n_boot": int(len(diff))}
