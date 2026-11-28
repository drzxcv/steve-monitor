"""Evaluate a trained run and print the main table (time-only, XGB/CNN latest/history), bootstrap CIs and stopping.

    python scripts/evaluate.py --config configs/monitors.yaml [--split val] [--set key=value ...]

Test is evaluated once, after G2: rerunning on test needs --force. Use --split val for dry runs.
"""
from __future__ import annotations

import argparse

from steve_monitor.pipeline import evaluate, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/monitors.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--force", action="store_true", help="overwrite existing test results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    evaluate(load_config(args.config, args.set), split=args.split, force=args.force)


if __name__ == "__main__":
    main()
