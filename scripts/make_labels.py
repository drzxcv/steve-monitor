"""Derive labels from recorded inventories; safe to rerun after changing labels.py.

Adds target_count and label (latched at the first completion, PLAN.md D6) to each trial's
steps.npz, and target, first_completion_step, drop_backs and positive_fraction to its meta.json,
then prints per-task completion statistics.

  python scripts/make_labels.py                  # data/trials
  python scripts/make_labels.py --root data/smoke
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.labels import (  # noqa: E402
    completion_labels, count_target_items, drop_back_count, first_completion_step,
)


def label_trial(tdir: Path, target: int) -> dict:
    meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
    with np.load(tdir / "steps.npz") as f:
        arrays = dict(f)
    items = meta["inv_items"]
    # One pseudo-slot per item type: same totals as MineStudio's 36 slots, in the format labels.py expects.
    counts = np.array([
        count_target_items({i: {"type": item, "quantity": int(q)} for i, (item, q) in enumerate(zip(items, row))},
                           meta["task"])
        for row in arrays["inv_counts"]
    ], dtype=np.int16)
    arrays["target_count"] = counts
    arrays["label"] = completion_labels(counts, target)
    tmp = tdir / "steps.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, tdir / "steps.npz")
    meta.update(target=target, first_completion_step=first_completion_step(arrays["label"]),
                drop_backs=drop_back_count(counts, target), positive_fraction=float(arrays["label"].mean()))
    (tdir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/trials")
    ap.add_argument("--tasks-config", default="configs/tasks.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.tasks_config).read_text(encoding="utf-8"))
    for task, task_cfg in cfg["tasks"].items():
        metas = [label_trial(d, int(task_cfg["target_count"]))
                 for d in sorted((ROOT / args.root / task).glob("*")) if (d / "meta.json").exists()]
        if not metas:
            continue
        done = [m["first_completion_step"] for m in metas if m["first_completion_step"] is not None]
        print(f"{task}: {len(metas)} trials | completed {len(done)} ({len(done) / len(metas):.0%}) | "
              f"median first completion step {np.median(done) if done else float('nan'):.0f} | "
              f"positive steps {np.mean([m['positive_fraction'] for m in metas]):.0%} | "
              f"trials whose count drops back below the target {sum(m['drop_backs'] > 0 for m in metas)}")


if __name__ == "__main__":
    main()
