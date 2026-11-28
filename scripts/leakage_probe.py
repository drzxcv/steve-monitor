"""Pilot leakage probe (PLAN.md D4): can a model predict the label from one screen region alone?

For each region, a classifier sees only that region's pixels (downsampled), cross-validated by
world so no world is in both train and test folds. Reported as out-of-fold AUROC per task.
  hotbar_raw     unmasked hotbar: the positive control; it should predict the label easily
  hotbar_masked  the same region after masking: the advisor's check; constant gray -> chance
  hand, toasts   candidate extra masks, cropped after the HUD band is masked (the hand box overlaps
                 the hotbar and item-name tooltip); pre-registered rule: mask if AUROC >= 0.60

  python scripts/leakage_probe.py --split pilot      # needs scripts/make_labels.py first
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.hud_mask import BOXES, apply_mask, crop  # noqa: E402
from steve_monitor.video import read_frames  # noqa: E402

RULE_AUROC = 0.60
PROBES = {  # name -> (box to crop, crop from HUD-masked frames?)
    "hotbar_raw": ("hotbar", False),
    "hotbar_masked": ("hotbar", True),
    "hand": ("hand", True),
    "toasts": ("toasts", True),
}


def thumbnail(crops: np.ndarray, max_side: int = 32) -> np.ndarray:
    """Area-downsample each crop so its longer side is max_side; flatten to one row per frame."""
    h, w = crops.shape[1:3]
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.stack([cv2.resize(c, size, interpolation=cv2.INTER_AREA).ravel() for c in crops]).astype(np.float32) / 255


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/trials")
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--stride", type=int, default=5, help="use every k-th frame")
    ap.add_argument("--out", default="runs/pilot/leakage_probe.json")
    args = ap.parse_args()

    feats = {name: [] for name in PROBES}
    labels, worlds, tasks = [], [], []
    for tdir in sorted((ROOT / args.root).glob("*/*")):
        meta_path = tdir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["split"] != args.split:
            continue
        if "target" not in meta:
            sys.exit(f"{tdir} has no labels yet: run scripts/make_labels.py first")
        frames = read_frames(tdir / "frames.mp4", stride=args.stride)
        with np.load(tdir / "steps.npz") as steps:
            y = steps["label"][:: args.stride][: len(frames)]
        masked = apply_mask(frames, [BOXES["hud"]])
        for name, (box, use_mask) in PROBES.items():
            feats[name].append(thumbnail(crop(masked if use_mask else frames, BOXES[box])))
        labels.append(y)
        worlds.append(np.full(len(y), meta["seed"]))
        tasks.append(np.full(len(y), meta["task"]))
    if not labels:
        sys.exit(f"no labeled {args.split} trials under {args.root}")
    y, groups, task = np.concatenate(labels), np.concatenate(worlds), np.concatenate(tasks)

    n_folds = min(6, len(np.unique(groups)))
    results = {}
    print(f"{len(y)} frames from {len(np.unique(groups))} worlds, {y.mean():.0%} positive; {n_folds}-fold CV by world")
    for name in PROBES:
        X = np.concatenate(feats[name])
        oof = np.zeros(len(y))
        for train, test in GroupKFold(n_splits=n_folds).split(X, y, groups):
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X[train], y[train])
            oof[test] = clf.predict_proba(X[test])[:, 1]
        per_task = {t: (roc_auc_score(y[task == t], oof[task == t]) if len(np.unique(y[task == t])) == 2 else None)
                    for t in np.unique(task)}
        results[name] = per_task
        verdict = ""
        if not name.startswith("hotbar"):
            leaks = [a for a in per_task.values() if a is not None and a >= RULE_AUROC]
            verdict = f"  -> {'ADD TO MASK' if leaks else 'no mask needed'} (rule: AUROC >= {RULE_AUROC})"
        shown = ", ".join(f"{t} {a:.2f}" if a is not None else f"{t} n/a (one class)" for t, a in per_task.items())
        print(f"{name:14s} AUROC {shown}{verdict}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rule_auroc": RULE_AUROC, "stride": args.stride, "auroc": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
