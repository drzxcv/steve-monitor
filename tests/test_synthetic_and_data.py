import json

import numpy as np
import pytest

from steve_monitor.data import FeatureProjector, build_windows, load_split, window_trial
from steve_monitor.labels import drop_back_count
from steve_monitor.synthetic import ACTION_COLUMNS, _directions, simulate_trial
from conftest import D_SMALL, T_SMALL


def test_synthetic_files_follow_the_data_contract(tiny_root, splits):
    seed = splits["train"][0]
    tdir = tiny_root / "trials" / "logs" / str(seed)
    with np.load(tdir / "steps.npz") as steps:
        assert steps["target_count"].dtype == np.int16 and steps["target_count"].shape == (T_SMALL,)
        assert steps["label"].dtype == np.uint8
        assert steps["actions"].dtype == np.float32 and steps["actions"].shape == (T_SMALL, len(ACTION_COLUMNS))
        assert steps["gui_open"].dtype == bool
        label = steps["label"]
    meta = json.loads((tdir / "meta.json").read_text())
    for key in ("seed", "task", "split", "prompt", "cond_scale", "target", "T", "first_completion_step",
                "action_columns", "minestudio_ref", "weights_revision", "git_commit", "wall_seconds"):
        assert key in meta
    assert meta["split"] == "train" and meta["seed"] == seed
    fc = meta["first_completion_step"]
    assert fc == (int(np.flatnonzero(label)[0]) if label.any() else None)
    feats = np.load(tiny_root / "features" / "synthetic" / "logs" / f"{seed}.npy")
    assert feats.dtype == np.float16 and feats.shape == (T_SMALL, D_SMALL)


def test_synthetic_trials_vary_and_some_never_complete():
    dirs = _directions(0, ["logs", "dirt"], 32)
    trials = [simulate_trial(np.random.default_rng(i), "dirt", 16, 600, dirs) for i in range(300)]
    fcs = [np.flatnonzero(t["label"])[0] if t["label"].any() else None for t in trials]
    never = np.mean([fc is None for fc in fcs])
    assert 0.12 < never < 0.28
    done = [fc for fc in fcs if fc is not None]
    assert np.std(done) > 50                                   # completion times vary
    drops = sum(drop_back_count(t["target_count"], 16) for t in trials)
    assert drops > 30                                          # counts occasionally drop back below the target
    assert all((np.diff(t["label"].astype(int)) >= 0).all() for t in trials)   # labels latch anyway (D6)


def test_windows_pad_with_frame_zero_and_align_actions(tiny_root, splits):
    trials = load_split(tiny_root, "synthetic", "train", splits, ["logs", "dirt"])
    proj = FeatureProjector.fit(trials, n_components=8)
    trial = trials[0]
    z = proj.transform(trial.features)
    H = 4
    ws = window_trial(trial, z, H, 1200, ("logs", "dirt"))
    P = z.shape[1]
    # t = 1: frames (0, 0, 0, 1), actions (0, 0, 0, a_0)
    assert np.allclose(ws.seq[1, :, :P], z[[0, 0, 0, 1]])
    assert np.allclose(ws.seq[1, :3, P:], 0) and np.allclose(ws.seq[1, 3, P:], trial.actions[0])
    # t = 10: frames 7..10, actions a_6..a_9
    assert np.allclose(ws.seq[10, :, :P], z[7:11])
    assert np.allclose(ws.seq[10, :, P:], trial.actions[6:10])
    assert np.allclose(ws.static[10], [1.0, 0.0, 10 / 1200])
    assert ws.index[10]["t"] == 10 and ws.index[10]["seed"] == trial.seed and ws.y[10] == trial.label[10]


def test_latest_frame_only_and_stride(tiny_root, splits):
    trials = load_split(tiny_root, "synthetic", "train", splits, ["logs", "dirt"])
    proj = FeatureProjector.fit(trials, n_components=8)
    ws1 = build_windows(trials, proj, 1, T_SMALL, ("logs", "dirt"))
    assert ws1.seq.shape == (len(trials) * T_SMALL, 1, 8 + len(ACTION_COLUMNS))
    assert ws1.flat().shape[1] == 8 + len(ACTION_COLUMNS) + 3
    ws_k = build_windows(trials, proj, 1, T_SMALL, ("logs", "dirt"), stride=5)
    assert len(ws_k) == len(trials) * T_SMALL // 5 and np.all(ws_k.index["t"] % 5 == 0)
    with pytest.raises(ValueError):
        build_windows(trials, proj, 0, T_SMALL, ("logs", "dirt"))
