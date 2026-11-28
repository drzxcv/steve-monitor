"""XGBoost monitor on flattened windows (D8), early-stopped on val log-loss."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from steve_monitor.data import WindowSet


def resolve_device(device: str | None) -> str:
    if device not in (None, "auto"):
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class XGBMonitor:
    kind = "xgb"

    def __init__(
        self,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        min_child_weight: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.5,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 50,
        device: str | None = "auto",
        seed: int = 0,
    ):
        self.params = dict(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
            min_child_weight=min_child_weight, subsample=subsample, colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda, early_stopping_rounds=early_stopping_rounds,
        )
        self.device = device
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None

    def fit(self, train: WindowSet, val: WindowSet) -> dict:
        device = resolve_device(self.device)
        self.model = xgb.XGBClassifier(
            **self.params, tree_method="hist", device=device, eval_metric="logloss",
            random_state=self.seed, n_jobs=-1,
        )
        self.model.fit(train.flat(), train.y, eval_set=[(val.flat(), val.y)], verbose=False)
        # Predict on the host: inputs are numpy arrays, and a monitor scores one step at a time.
        self.model.set_params(device="cpu")
        return {"device": device, "best_iteration": int(self.model.best_iteration)}

    def predict_proba(self, ws: WindowSet) -> np.ndarray:
        return self.model.predict_proba(ws.flat())[:, 1].astype(np.float64)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path / "model.json")
        meta = {"params": self.params, "device": self.device, "seed": self.seed}
        (path / "xgb.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "XGBMonitor":
        path = Path(path)
        meta = json.loads((path / "xgb.json").read_text(encoding="utf-8"))
        monitor = cls(**meta["params"], device=meta["device"], seed=meta["seed"])
        monitor.model = xgb.XGBClassifier(device="cpu")
        monitor.model.load_model(path / "model.json")
        return monitor
