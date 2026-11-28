"""Synthetic trials in the exact on-disk layout of the data contract (docs/PLAN.md).

They exist so the modeling and evaluation code can be built and tested before real
gameplay exists. A latent collection process drives both the item count (labels) and
the per-frame features, so a monitor can learn something, and history helps: single
frames are noisy, and item pickups leave a short trace in the features and the actions.

Usage:
    python -m steve_monitor.synthetic --root data/synthetic --n-per-split 20 --T 1200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from steve_monitor.labels import completion_labels, first_completion_step
from steve_monitor.splits import load_splits

ACTION_COLUMNS = (
    "forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use",
    "camera_pitch", "camera_yaw",
)
ATTACK = ACTION_COLUMNS.index("attack")


def _directions(rng_seed: int, tasks: list[str], D: int) -> dict[str, np.ndarray]:
    """Fixed feature-space directions shared by all trials, so the signal is learnable across worlds."""
    rng = np.random.default_rng([rng_seed, 0])

    def unit():
        v = rng.standard_normal(D)
        return v / np.linalg.norm(v)

    dirs = {"event": unit(), "blank": rng.standard_normal(D) * 0.3}
    for task in tasks:
        dirs[f"progress/{task}"] = unit()
        dirs[f"task/{task}"] = unit()
    return dirs


def _event_times(rng: np.random.Generator, target: int, T: int, completes: bool) -> np.ndarray:
    """Steps at which one item is picked up."""
    if completes:
        t_c = int(rng.uniform(0.1, 0.8) * T)                     # first completion step
        t_c = min(max(t_c, target), T - 1)
        t_start = min(int(rng.uniform(0.0, 0.5) * t_c), t_c - target + 1)
        before = rng.choice(np.arange(t_start, t_c), size=target - 1, replace=False)
        rate = target / (t_c - t_start + 1)                      # keep collecting after completion
        after, t = [], float(t_c)
        while True:
            t += rng.exponential(1.0 / rate)
            if t >= T:
                break
            after.append(int(t))
        return np.sort(np.concatenate([before, [t_c], after]).astype(int))
    n = int(rng.integers(0, target))                             # stalls short of the target
    return np.sort(rng.choice(np.arange(int(0.1 * T), T), size=n, replace=False))


def simulate_trial(
    rng: np.random.Generator,
    task: str,
    target: int,
    T: int,
    dirs: dict[str, np.ndarray],
    p_never: float = 0.2,
    p_flip: float = 0.3,
    noise: float = 1.0,
) -> dict[str, np.ndarray]:
    """One trial: steps.npz arrays plus the feature matrix."""
    D = dirs["event"].shape[0]
    completes = rng.random() >= p_never
    events = _event_times(rng, target, T, completes)

    pickups = np.zeros(T, dtype=np.int64)
    np.add.at(pickups, events, 1)
    count = np.cumsum(pickups)
    fc = int(np.flatnonzero(count >= target)[0]) if completes else None
    if fc is not None and fc + 2 < T and rng.random() < p_flip:   # e.g. the agent places dirt it collected
        t_f = int(rng.integers(fc + 1, T - 1))
        count[t_f:t_f + int(rng.integers(5, 60))] = target - 1

    actions = np.zeros((T, len(ACTION_COLUMNS)), dtype=np.float32)
    actions[:, :7] = rng.random((T, 7)) < 0.3
    actions[:, ATTACK] = rng.random(T) < 0.1
    actions[:, ACTION_COLUMNS.index("use")] = rng.random(T) < 0.02
    actions[:, -2:] = rng.normal(0.0, 2.0, size=(T, 2))
    for t in events:                                             # chopping/digging precedes each pickup
        actions[max(t - 8, 0):t, ATTACK] = 1.0

    gui_open = np.zeros(T, dtype=bool)
    for t0 in np.flatnonzero(rng.random(T) < 0.002):
        gui_open[t0:t0 + int(rng.integers(10, 40))] = True

    trace = np.zeros(T)                                          # short pickup animation after each event
    for t in events:
        span = np.arange(t, min(t + 6, T))
        trace[span] += np.exp(-(span - t) / 2.0)
    progress = np.minimum(count / target, 1.5)
    world = rng.normal(0.0, 0.5, size=D)                         # per-world nuisance offset
    features = (
        world
        + dirs[f"task/{task}"]
        + 3.0 * progress[:, None] * dirs[f"progress/{task}"]
        + 2.0 * trace[:, None] * dirs["event"]
        + noise * rng.standard_normal((T, D))
    )
    features[gui_open] = dirs["blank"]                           # blanked frames give constant features (D5)

    return {
        "target_count": count.astype(np.int16),
        "label": completion_labels(count, target),
        "actions": actions,
        "gui_open": gui_open,
        "features": features.astype(np.float16),
    }


def write_synthetic_dataset(
    data_root: Path | str,
    splits: dict[str, list[int]],
    tasks: dict[str, dict],
    n_per_split: int | dict[str, int] | None = None,
    T: int = 1200,
    D: int = 512,
    encoder: str = "synthetic",
    rng_seed: int = 0,
    p_never: float = 0.2,
    p_flip: float = 0.3,
) -> list[dict]:
    """Write trials for the first `n_per_split` seeds of train/val/test; returns their meta dicts.

    `tasks` maps task name to {"prompt": ..., "target_count": ...}, as in configs/tasks.yaml.
    The pilot seeds are never written: they are not study worlds.
    """
    data_root = Path(data_root)
    task_names = list(tasks)
    dirs = _directions(rng_seed, task_names, D)
    metas = []
    for split in ("train", "val", "test"):
        n = n_per_split.get(split) if isinstance(n_per_split, dict) else n_per_split
        for seed in splits[split][:n]:
            for ti, task in enumerate(task_names):
                target = int(tasks[task]["target_count"])
                rng = np.random.default_rng([rng_seed, ti, seed])
                trial = simulate_trial(rng, task, target, T, dirs, p_never=p_never, p_flip=p_flip)

                tdir = data_root / "trials" / task / str(seed)
                tdir.mkdir(parents=True, exist_ok=True)
                np.savez(tdir / "steps.npz", **{k: v for k, v in trial.items() if k != "features"})
                fdir = data_root / "features" / encoder / task
                fdir.mkdir(parents=True, exist_ok=True)
                np.save(fdir / f"{seed}.npy", trial["features"])

                meta = {
                    "seed": int(seed), "task": task, "split": split,
                    "prompt": tasks[task].get("prompt", ""), "cond_scale": 4.0,
                    "target": target, "T": T,
                    "first_completion_step": first_completion_step(trial["label"]),
                    "action_columns": list(ACTION_COLUMNS),
                    "minestudio_ref": "synthetic", "weights_revision": "synthetic",
                    "git_commit": None, "wall_seconds": 0.0, "synthetic": True,
                }
                (tdir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
                metas.append(meta)
    return metas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="data/synthetic")
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--tasks", default="configs/tasks.yaml")
    ap.add_argument("--n-per-split", type=int, default=20, help="worlds per split (default 20)")
    ap.add_argument("--T", type=int, default=1200)
    ap.add_argument("--D", type=int, default=512)
    ap.add_argument("--encoder", default="synthetic")
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args()

    tasks = yaml.safe_load(Path(args.tasks).read_text(encoding="utf-8"))["tasks"]
    metas = write_synthetic_dataset(
        args.root, load_splits(Path(args.splits)), tasks, n_per_split=args.n_per_split,
        T=args.T, D=args.D, encoder=args.encoder, rng_seed=args.rng_seed,
    )
    done = sum(m["first_completion_step"] is not None for m in metas)
    print(f"wrote {len(metas)} trials to {args.root} ({done / len(metas):.0%} complete)")


if __name__ == "__main__":
    main()
