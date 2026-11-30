"""Save every frozen monitor's per-step probabilities for one split, for figures and error analysis.

    python scripts/export_predictions.py --split test [--config configs/monitors_matched.yaml]
    -> runs/<run>/predictions_<split>.npz  (+ .json with each monitor's threshold and k)

No selection happens here: the models, thresholds and k are the ones frozen at G2 (PLAN.md), so
the probabilities are exactly those evaluate.py scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steve_monitor.baselines import TimeOnlyMonitor
from steve_monitor.data import FeatureProjector, load_split
from steve_monitor.models import load_monitor
from steve_monitor.pipeline import MODELS, _windows, load_config, run_dir, task_protocol
from steve_monitor.splits import load_splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/monitors.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = run_dir(cfg)
    task_names, T_max = task_protocol(cfg)
    trials = load_split(cfg["data_root"], cfg["encoder"], args.split, load_splits(Path(cfg["splits"])), task_names)
    ws = _windows(cfg, trials, FeatureProjector.load(out / "projector.pkl"), task_names, T_max)
    index = ws[1].index
    arrays = {"task": index["task"], "seed": index["seed"], "t": index["t"], "y": ws[1].y}
    info = {"split": args.split, "run": cfg["run_name"], "monitors": {}}

    time_mon = TimeOnlyMonitor.load(out / "time_only.json")
    arrays["p_time"] = time_mon.predict_proba(ws[1]).astype(np.float32)
    info["monitors"]["time"] = {"tau": time_mon.tau}
    for kind in MODELS:
        for variant, H in cfg["history_lengths"].items():
            if not np.array_equal(ws[H].index, index):
                raise RuntimeError("window sets disagree on sample order")
            for mdir in sorted((out / "models" / f"{kind}_{variant}").glob("seed*")):
                meta = json.loads((mdir / "monitor.json").read_text(encoding="utf-8"))
                name = f"{kind}_{variant}_seed{meta['seed']}"
                arrays[f"p_{name}"] = load_monitor(kind, mdir).predict_proba(ws[H]).astype(np.float32)
                info["monitors"][name] = {"threshold": meta["threshold"], "k": meta["k"], "H": H}
    path = out / f"predictions_{args.split}.npz"
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"wrote {path} ({len(index)} steps, {len(info['monitors'])} monitors)")


if __name__ == "__main__":
    main()
