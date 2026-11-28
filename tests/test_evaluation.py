import itertools

import numpy as np

from steve_monitor import bootstrap, stopping
from steve_monitor.baselines import TimeOnlyMonitor
from steve_monitor.data import INDEX_DTYPE, WindowSet
from steve_monitor.metrics import confusion, f1, macro_f1, select_threshold

TASKS = ("logs", "dirt")


def test_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.3
    p = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    tasks = np.array(["logs", "dirt"] * 200)
    thr, best = select_threshold(y, p, tasks, TASKS, n_candidates=10_000)
    brute = max(macro_f1(y, p >= c, tasks, TASKS) for c in np.unique(p))
    assert np.isclose(best, brute) and np.isclose(macro_f1(y, p >= thr, tasks, TASKS), best)


def test_confusion_and_f1():
    y, yhat = np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 1])
    assert confusion(y, yhat) == [[1, 1], [1, 2]]
    assert np.isclose(f1(y, yhat), 2 * 2 / (2 * 2 + 1 + 1))


def _windows(y_by_trial: dict) -> WindowSet:
    idx, ys = [], []
    for (task, seed), y in y_by_trial.items():
        for t, v in enumerate(y):
            idx.append((task, seed, t))
            ys.append(v)
    index = np.array(idx, dtype=INDEX_DTYPE)
    n = len(ys)
    return WindowSet(np.zeros((n, 1, 1), np.float32), np.zeros((n, 3), np.float32),
                     np.array(ys, np.uint8), index, TASKS)


def test_time_only_threshold_maximizes_val_f1():
    T = 50
    trials = {(task, s): (np.arange(T) >= fc).astype(np.uint8)
              for (task, s), fc in zip(itertools.product(TASKS, range(6)), [10, 20, 30, 15, 25, 35] * 2)}
    ws = _windows(trials)
    mon = TimeOnlyMonitor(T_max=T)
    mon.fit(ws, ws)
    for task in TASKS:
        rows = ws.index["task"] == task
        best = max(f1(ws.y[rows], ws.index["t"][rows] >= tau) for tau in range(T + 2))
        assert np.isclose(f1(ws.y[rows], mon.predict(ws)[rows]), best)
    p = mon.predict_proba(ws)
    assert p.min() >= 0 and p.max() <= 1


def test_bootstrap_resamples_worlds_with_both_tasks():
    worlds = [11, 22, 33]
    y = np.array([1, 0, 1, 1, 0, 1])
    index = np.array([("logs", 11, 0), ("dirt", 11, 0), ("logs", 22, 0), ("dirt", 22, 0),
                      ("logs", 33, 0), ("dirt", 33, 0)], dtype=INDEX_DTYPE)
    c = bootstrap.world_counts(y, y, index, worlds, TASKS)
    assert c.shape == (3, 2, 3) and c[:, :, 0].sum() == 4
    w = bootstrap.resample_worlds(3, n_boot=500, seed=0)
    assert w.shape == (500, 3) and np.all(w.sum(1) == 3)
    assert np.allclose(bootstrap.macro_f1_replicates([c], w)[w[:, 1] > 0], 1.0)  # perfect predictions; world 22 has positives of both tasks


def test_paired_difference_of_a_model_with_itself_is_zero():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 50, size=(20, 2, 3))
    w = bootstrap.resample_worlds(20, 300, seed=1)
    d = bootstrap.paired_difference([c, c], [c], w)
    assert d["diff"] == 0 and d["ci"] == [0.0, 0.0]


def test_stop_needs_k_consecutive_steps():
    p = np.array([0.9, 0.1, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9])
    assert stopping.stop_step(p, 0.5, 1) == 0
    assert stopping.stop_step(p, 0.5, 2) == 3
    assert stopping.stop_step(p, 0.5, 3) == 7
    assert stopping.stop_step(p, 0.5, 4) is None


def test_replay_outcomes():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    never = np.zeros(8, np.uint8)
    trials = [
        {"task": "logs", "seed": 1, "y": y, "p": np.array([0, 0, 0, 0, 0, 0.9, 0.9, 0.9])},     # 2 extra steps
        {"task": "logs", "seed": 2, "y": y, "p": np.array([0.9, 0, 0, 0, 0.9, 0.9, 0.9, 0.9])},  # premature at k=1
        {"task": "logs", "seed": 3, "y": y, "p": np.zeros(8)},                                  # miss
        {"task": "logs", "seed": 4, "y": never, "p": np.zeros(8)},                              # correct no stop
    ]
    rec = stopping.replay(trials, 0.5, 1)
    assert rec[0]["extra_steps"] == 2 and not rec[0]["premature"]
    assert rec[1]["premature"] and rec[1]["extra_steps"] is None
    assert rec[2]["miss"] and not rec[3]["miss"] and not rec[3]["premature"]
    s = stopping.summarize(rec)
    assert np.isclose(s["premature_rate"], 0.25) and np.isclose(s["miss_rate"], 1 / 3)
    k, _ = stopping.choose_k(trials, 0.5, [1, 2])
    assert k == 2                                   # k=2 removes the premature stop, keeps the timely one
