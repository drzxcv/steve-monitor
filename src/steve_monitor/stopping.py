"""Offline stopping replay (D10).

A monitor cannot influence the agent before it stops it, so replaying recorded trials gives
the online stop step exactly. Rule: stop at the first step where p >= threshold for k
consecutive steps. Per trial, relative to the first completion step fc:
  - premature: stopped before fc, or stopped in a trial that never completes;
  - extra steps: stop - fc for stops at or after fc;
  - miss: the trial completes but the monitor never stops it.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from steve_monitor.labels import first_completion_step


def stop_step(p: np.ndarray, threshold: float, k: int) -> int | None:
    """First t with p[t-k+1..t] >= threshold, or None."""
    run = 0
    for t, hit in enumerate(np.asarray(p) >= threshold):
        run = run + 1 if hit else 0
        if run >= k:
            return t
    return None


def trial_sequences(index: np.ndarray, p: np.ndarray, y: np.ndarray) -> list[dict]:
    """Group per-step scores into per-trial sequences ordered by t. Needs every step (stride 1)."""
    out = []
    keys = sorted({(str(t), int(s)) for t, s in zip(index["task"], index["seed"])})
    for task, seed in keys:
        rows = np.flatnonzero((index["task"] == task) & (index["seed"] == seed))
        rows = rows[np.argsort(index["t"][rows])]
        if not np.array_equal(index["t"][rows], np.arange(len(rows))):
            raise ValueError(f"{task}/{seed}: stopping replay needs every step from 0")
        out.append({"task": task, "seed": seed, "p": p[rows], "y": y[rows]})
    return out


def replay(trials: Sequence[dict], threshold: float, k: int) -> list[dict]:
    records = []
    for tr in trials:
        fc = first_completion_step(tr["y"])
        stop = stop_step(tr["p"], threshold, k)
        records.append({
            "task": tr["task"], "seed": tr["seed"], "first_completion": fc, "stop": stop,
            "premature": stop is not None and (fc is None or stop < fc),
            "miss": fc is not None and stop is None,
            "extra_steps": stop - fc if (stop is not None and fc is not None and stop >= fc) else None,
            "label_at_stop": int(tr["y"][stop]) if stop is not None else None,
        })
    return records


def summarize(records: Sequence[dict]) -> dict:
    n = len(records)
    completed = [r for r in records if r["first_completion"] is not None]
    extra = [r["extra_steps"] for r in records if r["extra_steps"] is not None]
    return {
        "n_trials": n,
        "n_completed": len(completed),
        "premature_rate": float(np.mean([r["premature"] for r in records])) if n else 0.0,
        "miss_rate": float(np.mean([r["miss"] for r in completed])) if completed else 0.0,
        "timely_rate": len(extra) / len(completed) if completed else 0.0,
        "extra_steps_mean": float(np.mean(extra)) if extra else None,
        "extra_steps_median": float(np.median(extra)) if extra else None,
    }


def choose_k(trials: Sequence[dict], threshold: float, ks: Sequence[int]) -> tuple[int, dict]:
    """k on val: fewest premature stops + misses (as rates), ties broken by fewer extra steps, then smaller k."""
    def cost(k):
        s = summarize(replay(trials, threshold, k))
        extra = s["extra_steps_mean"] if s["extra_steps_mean"] is not None else np.inf
        return (round(s["premature_rate"] + s["miss_rate"], 9), extra, k), s

    scored = [cost(k) for k in ks]
    best = min(scored, key=lambda item: item[0])
    return int(best[0][2]), best[1]


def time_only_sequences(trials: Sequence[dict], tau: dict[str, int]) -> list[dict]:
    """Replace scores by the time-only decision 1[t >= tau_task]; replay with threshold 0.5, k = 1."""
    return [{**tr, "p": (np.arange(len(tr["y"])) >= tau[tr["task"]]).astype(float)} for tr in trials]
