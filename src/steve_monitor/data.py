"""Trial loading and windowed monitor inputs (docs/PLAN.md, D8 and the data contract).

The monitor input at step t is built from frames and actions up to t only:
  - PCA features of frames t-H+1..t, left-padded with frame 0 (with a frame gap g:
    t-(H-1)g, ..., t-g, t);
  - actions a_{t-H}..a_{t-1}, the actions that produced those frames (zeros before the start);
  - optionally, running totals: the sum of all actions before each frame, / T_max;
  - task one-hot and t / T_max.
Labels (`label`, `target_count`) are read for targets only, never as inputs.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

INDEX_DTYPE = np.dtype([("task", "U16"), ("seed", np.int64), ("t", np.int32)])


@dataclass
class Trial:
    task: str
    seed: int
    split: str
    features: np.ndarray   # float16 [T, D], masked-frame features
    actions: np.ndarray    # float32 [T, A]
    label: np.ndarray      # uint8 [T]
    meta: dict

    @property
    def T(self) -> int:
        return len(self.label)


def trial_dir(data_root: Path | str, task: str, seed: int) -> Path:
    return Path(data_root) / "trials" / task / str(seed)


def feature_path(data_root: Path | str, encoder: str, task: str, seed: int) -> Path:
    return Path(data_root) / "features" / encoder / task / f"{seed}.npy"


def load_trial(data_root: Path | str, encoder: str, task: str, seed: int) -> Trial:
    tdir = trial_dir(data_root, task, seed)
    meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
    with np.load(tdir / "steps.npz") as steps:
        actions = steps["actions"].astype(np.float32)
        label = steps["label"].astype(np.uint8)
    features = np.load(feature_path(data_root, encoder, task, seed))
    if not (len(features) == len(actions) == len(label)):
        raise ValueError(f"{task}/{seed}: features, actions and labels disagree on T")
    return Trial(task, int(seed), meta.get("split", ""), features, actions, label, meta)


def load_split(
    data_root: Path | str,
    encoder: str,
    split: str,
    splits: dict[str, list[int]],
    tasks: list[str] | tuple[str, ...],
) -> list[Trial]:
    """All trials of `split` that exist on disk. Membership comes from configs/splits.json, not from meta."""
    trials = []
    for task in tasks:
        for seed in splits[split]:
            if not (trial_dir(data_root, task, seed) / "steps.npz").exists():
                continue
            if not feature_path(data_root, encoder, task, seed).exists():
                continue
            trial = load_trial(data_root, encoder, task, seed)
            if trial.split and trial.split != split:
                raise ValueError(f"{task}/{seed} is in {split} per splits.json but its meta says {trial.split}")
            trial.split = split
            trials.append(trial)
    return trials


class FeatureProjector:
    """PCA 512 -> 64 (D8). Fit on train worlds only, then applied unchanged to val and test."""

    def __init__(self, pca: PCA):
        self.pca = pca

    @classmethod
    def fit(cls, trials: list[Trial], n_components: int = 64, max_frames: int | None = 400_000,
            seed: int = 0) -> "FeatureProjector":
        bad = sorted({t.split for t in trials if t.split != "train"})
        if bad:
            raise ValueError(f"PCA must be fit on train worlds only; got trials from {bad}")
        frames = np.concatenate([t.features for t in trials]).astype(np.float32)
        if max_frames is not None and len(frames) > max_frames:
            rows = np.random.default_rng(seed).choice(len(frames), size=max_frames, replace=False)
            frames = frames[np.sort(rows)]
        n_components = min(n_components, frames.shape[1], len(frames))
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed).fit(frames)
        return cls(pca)

    @property
    def n_components(self) -> int:
        return int(self.pca.n_components_)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.pca.transform(features.astype(np.float32)).astype(np.float32)

    def save(self, path: Path | str) -> None:
        Path(path).write_bytes(pickle.dumps(self.pca))

    @classmethod
    def load(cls, path: Path | str) -> "FeatureProjector":
        return cls(pickle.loads(Path(path).read_bytes()))


@dataclass
class WindowSet:
    """Samples for both monitors. XGBoost uses `flat()`, the CNN uses `seq` and `static` as a sequence."""

    seq: np.ndarray         # float32 [N, H, P + A]: PCA features of frames t-H+1..t | actions a_{t-H}..a_{t-1}
    static: np.ndarray      # float32 [N, K + 1]: task one-hot | t / T_max
    y: np.ndarray           # uint8 [N]: label at frame t (target only)
    index: np.ndarray       # INDEX_DTYPE [N]: (task, seed, t)
    task_names: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.y)

    @property
    def H(self) -> int:
        return self.seq.shape[1]

    def flat(self) -> np.ndarray:
        return np.concatenate([self.seq.reshape(len(self), -1), self.static], axis=1)

    def subset(self, rows) -> "WindowSet":
        return WindowSet(self.seq[rows], self.static[rows], self.y[rows], self.index[rows], self.task_names)


def window_trial(
    trial: Trial,
    projected: np.ndarray,
    H: int,
    T_max: int,
    task_names: tuple[str, ...],
    steps: np.ndarray | None = None,
    frame_gap: int = 1,
    running_totals: bool = False,
) -> WindowSet:
    """Windows of one trial at `steps` (default: every step). `projected` is the trial's PCA features.

    The window for step t holds frames t-(H-1)g, ..., t-g, t for frame gap g, left-padded with
    frame 0, each with the action that produced it. With `running_totals`, each position also gets
    the sum of every action before that frame, divided by T_max: the main study's design (D13).
    """
    T = trial.T
    ts = np.arange(T) if steps is None else np.asarray(steps)
    pos = ts[:, None] + np.arange(-H + 1, 1) * frame_gap
    frame_idx = np.clip(pos, 0, None)                                 # left-pad with frame 0
    action_idx = pos - 1                                              # the action that produced each frame
    acts = trial.actions[np.clip(action_idx, 0, None)]
    acts[action_idx < 0] = 0.0                                        # no action precedes frame 0
    parts = [projected[frame_idx], acts]
    if running_totals:
        before = np.zeros((T + 1, trial.actions.shape[1]), np.float32)   # before[f] = a_0 + ... + a_{f-1}
        np.cumsum(trial.actions, axis=0, out=before[1:])
        parts.append(before[frame_idx] / T_max)
    seq = np.concatenate(parts, axis=2).astype(np.float32)

    static = np.zeros((len(ts), len(task_names) + 1), dtype=np.float32)
    static[:, task_names.index(trial.task)] = 1.0
    static[:, -1] = ts / T_max

    index = np.empty(len(ts), dtype=INDEX_DTYPE)
    index["task"], index["seed"], index["t"] = trial.task, trial.seed, ts
    return WindowSet(seq, static, trial.label[ts].copy(), index, task_names)


def build_windows(
    trials: list[Trial],
    projector: FeatureProjector,
    H: int,
    T_max: int,
    task_names: tuple[str, ...],
    stride: int = 1,
    frame_gap: int = 1,
    running_totals: bool = False,
) -> WindowSet:
    """Windows for all trials. `stride` > 1 keeps every k-th step (training only; val/test use 1)."""
    if H < 1 or stride < 1 or frame_gap < 1:
        raise ValueError("H, stride and frame_gap must be >= 1")
    parts = [
        window_trial(t, projector.transform(t.features), H, T_max, task_names, np.arange(0, t.T, stride),
                     frame_gap=frame_gap, running_totals=running_totals)
        for t in trials
    ]
    if not parts:
        raise ValueError("no trials to window")
    return WindowSet(
        np.concatenate([p.seq for p in parts]),
        np.concatenate([p.static for p in parts]),
        np.concatenate([p.y for p in parts]),
        np.concatenate([p.index for p in parts]),
        tuple(task_names),
    )
