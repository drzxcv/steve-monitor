"""Train both monitors and the time-only baseline; select configs, thresholds and stopping k on val.

    python scripts/train.py --config configs/monitors.yaml [--set key=value ...]
"""
from __future__ import annotations

import argparse

from steve_monitor.pipeline import load_config, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/monitors.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config keys, e.g. data_root=data/synthetic tcn.params.max_epochs=5")
    args = ap.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
