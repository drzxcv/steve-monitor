"""Choose the stopping-rule k on val again for a trained run, from the config's stopping_k grid (PLAN.md D14).

    python scripts/select_stopping.py --config configs/monitors.yaml [--set key=value ...]

Models and thresholds are untouched; only k is re-chosen on val. Run it before evaluate.py.
"""
from __future__ import annotations

import argparse

from steve_monitor.pipeline import load_config, reselect_stopping


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/monitors.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    reselect_stopping(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
