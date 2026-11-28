"""Completion monitors. Both take the same WindowSet: XGBoost flattened, the CNN as a sequence."""
from __future__ import annotations


def make_monitor(kind: str, params: dict, seed: int):
    """Build an unfitted monitor of `kind` ("xgb" or "tcn") from merged hyperparameters."""
    if kind == "xgb":
        from steve_monitor.models.xgb import XGBMonitor
        return XGBMonitor(seed=seed, **params)
    if kind == "tcn":
        from steve_monitor.models.tcn import TCNMonitor
        return TCNMonitor(seed=seed, **params)
    raise ValueError(f"unknown monitor kind {kind!r}")


def load_monitor(kind: str, path):
    if kind == "xgb":
        from steve_monitor.models.xgb import XGBMonitor
        return XGBMonitor.load(path)
    if kind == "tcn":
        from steve_monitor.models.tcn import TCNMonitor
        return TCNMonitor.load(path)
    raise ValueError(f"unknown monitor kind {kind!r}")
