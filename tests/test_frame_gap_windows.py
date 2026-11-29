"""Windows with a frame gap and running action totals (the main study's input design, PLAN.md D13)."""
from pathlib import Path

import numpy as np

from steve_monitor.data import Trial, window_trial
from steve_monitor.pipeline import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TASKS = ("logs", "dirt")


def toy_trial(T: int = 12, A: int = 2) -> Trial:
    actions = np.arange(1, T * A + 1, dtype=np.float32).reshape(T, A)    # every a_t is distinct
    return Trial("logs", 1, "train", np.zeros((T, 4), np.float16), actions, np.zeros(T, np.uint8), {})


def test_frame_gap_picks_spaced_frames_and_the_actions_that_produced_them():
    trial = toy_trial()
    z = np.arange(trial.T, dtype=np.float32)[:, None]                    # feature value = frame index
    ws = window_trial(trial, z, H=4, T_max=100, task_names=TASKS, frame_gap=3)
    assert ws.seq[10, :, 0].tolist() == [1, 4, 7, 10]
    assert np.array_equal(ws.seq[10, :, 1:3], trial.actions[[0, 3, 6, 9]])
    assert ws.seq[4, :, 0].tolist() == [0, 0, 1, 4]                      # padded with frame 0
    assert np.array_equal(ws.seq[4, :, 1:3], [[0, 0], [0, 0], trial.actions[0], trial.actions[3]])


def test_running_totals_sum_only_earlier_actions():
    trial = toy_trial()
    z = np.zeros((trial.T, 1), np.float32)
    kw = dict(H=2, T_max=100, task_names=TASKS, frame_gap=5, running_totals=True)
    ws = window_trial(trial, z, **kw)
    totals = ws.seq[:, :, 3:5]                                           # channels: z | action | totals
    assert np.allclose(totals[7, 1], trial.actions[:7].sum(0) / 100)    # frame 7: a_0 .. a_6
    assert np.allclose(totals[7, 0], trial.actions[:2].sum(0) / 100)    # frame 2: a_0, a_1
    assert np.allclose(totals[3, 0], 0)                                  # padded position
    actions = trial.actions.copy()
    actions[7:] = -99                                                    # change actions from step 7 on
    later = window_trial(Trial("logs", 1, "train", trial.features, actions, trial.label, {}), z, **kw)
    assert np.array_equal(later.seq[:8], ws.seq[:8])                     # windows up to t = 7 are unchanged


def test_matched_config_extends_the_main_config():
    cfg = load_config(CONFIGS / "monitors_matched.yaml")
    main = load_config(CONFIGS / "monitors.yaml")
    assert cfg["run_name"] == "matched" and cfg["frame_gap"] == 32 and cfg["running_totals"] is True
    assert cfg["history_lengths"] == {"latest": 1, "history": 16}
    assert cfg["xgb"]["configs"] == [{"max_depth": 4}] and len(cfg["tcn"]["configs"]) == 1
    assert cfg["xgb"]["params"] == main["xgb"]["params"]                 # keys it doesn't set come from the base
    assert cfg["splits"] == main["splits"] and cfg["encoder"] == main["encoder"]
    assert "base" not in cfg
