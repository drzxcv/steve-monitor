"""Time-only monitor (advisor): declares completion once t passes a per-task step threshold.

The threshold tau_task is chosen on val to maximize that task's F1 of 1[t >= tau]. For the
Brier score it also reports a probability: the fraction of train trials of the task that
are complete at step t.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from steve_monitor.data import WindowSet
from steve_monitor.metrics import f1_from_counts


class TimeOnlyMonitor:
    kind = "time"

    def __init__(self, T_max: int):
        self.T_max = int(T_max)
        self.tau: dict[str, int] = {}
        self.curve: dict[str, np.ndarray] = {}

    def _per_step(self, ws: WindowSet, task: str):
        """Positives and sample counts at each t in 0..T_max for one task."""
        rows = ws.index["task"] == task
        t = np.minimum(ws.index["t"][rows], self.T_max)
        pos = np.bincount(t, weights=ws.y[rows], minlength=self.T_max + 1)
        n = np.bincount(t, minlength=self.T_max + 1).astype(np.float64)
        return pos, n

    def fit(self, train: WindowSet, val: WindowSet) -> dict:
        for task in train.task_names:
            pos, n = self._per_step(train, task)
            filled = np.maximum.accumulate(np.where(n > 0, np.arange(len(n)), 0))  # carry the last seen step forward
            self.curve[task] = np.divide(pos, n, out=np.zeros_like(pos), where=n > 0)[filled]

            pos, n = self._per_step(val, task)
            # Predicting 1 for t >= tau: tp = positives at t >= tau, fp = negatives at t >= tau.
            tp = np.cumsum(pos[::-1])[::-1]
            pred = np.cumsum(n[::-1])[::-1]
            fn = pos.sum() - tp
            f1 = f1_from_counts(np.stack([tp, pred - tp, fn], axis=1))
            f1 = np.append(f1, 0.0)                        # tau = T_max + 1: never declare completion
            self.tau[task] = int(np.argmax(f1))
        return {"tau": dict(self.tau)}

    def predict(self, ws: WindowSet) -> np.ndarray:
        tau = np.array([self.tau[task] for task in ws.index["task"]])
        return (ws.index["t"] >= tau).astype(np.uint8)

    def predict_proba(self, ws: WindowSet) -> np.ndarray:
        t = np.minimum(ws.index["t"], self.T_max)
        out = np.empty(len(ws))
        for task in ws.task_names:
            rows = ws.index["task"] == task
            out[rows] = self.curve[task][t[rows]]
        return out

    def save(self, path: Path | str) -> None:
        data = {"T_max": self.T_max, "tau": self.tau, "curve": {k: v.tolist() for k, v in self.curve.items()}}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "TimeOnlyMonitor":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        monitor = cls(data["T_max"])
        monitor.tau = {k: int(v) for k, v in data["tau"].items()}
        monitor.curve = {k: np.asarray(v) for k, v in data["curve"].items()}
        return monitor
