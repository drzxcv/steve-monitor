"""Step-level metrics (D10): per-task and macro F1 at a val-chosen threshold, confusion, Brier, latency."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np


def counts(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """[tp, fp, fn] for binary arrays."""
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    return np.array([np.sum(y & yhat), np.sum(~y & yhat), np.sum(y & ~yhat)], dtype=np.int64)


def f1_from_counts(c: np.ndarray) -> np.ndarray:
    """F1 from [..., 3] arrays of (tp, fp, fn); 0 where tp + fp + fn = 0."""
    c = np.asarray(c, dtype=np.float64)
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0)


def f1(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(f1_from_counts(counts(y, yhat)))


def confusion(y: np.ndarray, yhat: np.ndarray) -> list[list[int]]:
    """[[tn, fp], [fn, tp]]."""
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    return [[int(np.sum(~y & ~yhat)), int(np.sum(~y & yhat))],
            [int(np.sum(y & ~yhat)), int(np.sum(y & yhat))]]


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2))


def per_task_f1(y, yhat, tasks: np.ndarray, task_names: Sequence[str]) -> dict[str, float]:
    return {name: f1(y[tasks == name], yhat[tasks == name]) for name in task_names}


def macro_f1(y, yhat, tasks: np.ndarray, task_names: Sequence[str]) -> float:
    return float(np.mean(list(per_task_f1(y, yhat, tasks, task_names).values())))


def _counts_at_thresholds(y: np.ndarray, p: np.ndarray, cands: np.ndarray) -> np.ndarray:
    """[len(cands), 3] counts for yhat = p >= c, for every candidate c at once."""
    order = np.argsort(-p, kind="stable")
    p_desc, cum_y = p[order], np.cumsum(y[order].astype(np.int64))
    n_pred = np.searchsorted(-p_desc, -cands, side="right")            # #(p >= c)
    tp = np.where(n_pred > 0, cum_y[np.maximum(n_pred - 1, 0)], 0)
    pos = cum_y[-1] if len(cum_y) else 0
    return np.stack([tp, n_pred - tp, pos - tp], axis=1)


def select_threshold(y, p, tasks: np.ndarray, task_names: Sequence[str],
                     n_candidates: int = 1000) -> tuple[float, float]:
    """Single threshold on p that maximizes macro F1 over tasks. Call on val only."""
    y, p = np.asarray(y), np.asarray(p, np.float64)
    cands = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_candidates)))
    per_task = [f1_from_counts(_counts_at_thresholds(y[tasks == n], p[tasks == n], cands))
                for n in task_names]
    macro = np.mean(per_task, axis=0)
    best = int(np.argmax(macro))
    return float(cands[best]), float(macro[best])


def evaluate_predictions(y, yhat, p, tasks: np.ndarray, task_names: Sequence[str]) -> dict:
    """Step-level metrics for binary decisions `yhat` and scores `p` (Brier)."""
    per_task = per_task_f1(y, yhat, tasks, task_names)
    return {
        "macro_f1": float(np.mean(list(per_task.values()))),
        "f1": per_task,
        "brier": brier(y, p),
        "brier_per_task": {n: brier(y[tasks == n], p[tasks == n]) for n in task_names},
        "confusion": {n: confusion(y[tasks == n], yhat[tasks == n]) for n in task_names},
        "n": int(len(y)),
    }


def per_step_latency(predict_one: Callable[[], object], n_calls: int = 200, warmup: int = 10) -> float:
    """Median wall-clock seconds of one monitor call on a single window (batch size 1)."""
    for _ in range(warmup):
        predict_one()
    times = np.empty(n_calls)
    for i in range(n_calls):
        t0 = time.perf_counter()
        predict_one()
        times[i] = time.perf_counter() - t0
    return float(np.median(times))
