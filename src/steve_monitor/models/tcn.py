"""Small causal CNN monitor (D8; Bai et al., 2018): three dilated causal Conv1d layers, linear head on the last step.

It sees the same window as XGBoost: per step, the PCA features and the action that produced
the frame, with the task one-hot and t / T_max broadcast to every step. Inputs are
standardized with train statistics. Left padding inside the convolutions is zeros, so
outputs at a step never depend on later steps of the window.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from steve_monitor.data import WindowSet

DILATIONS = (1, 2, 4)


def auto_kernel_size(H: int, dilations=DILATIONS) -> int:
    """Smallest kernel whose receptive field 1 + (k-1)*sum(dilations) covers the window."""
    return max(2, 1 + math.ceil((H - 1) / sum(dilations)))


class CausalConvNet(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, kernel_size: int = 3,
                 dilations=DILATIONS, dropout: float = 0.1):
        super().__init__()
        self.pads = [(kernel_size - 1) * d for d in dilations]
        self.convs = nn.ModuleList()
        c = in_channels
        for d in dilations:
            self.convs.append(nn.Conv1d(c, hidden, kernel_size, dilation=d))
            c = hidden
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, H, C] -> logits [N]."""
        h = x.transpose(1, 2)
        for conv, pad in zip(self.convs, self.pads):
            h = self.drop(F.relu(conv(F.pad(h, (pad, 0)))))
        return self.head(h[:, :, -1]).squeeze(-1)


class TCNMonitor:
    kind = "tcn"

    def __init__(
        self,
        hidden: int = 64,
        kernel_size: int | str = "auto",
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 30,
        patience: int = 4,
        eval_every: int = 50,
        device: str | None = "auto",
        seed: int = 0,
    ):
        # Early stopping checks val BCE every `eval_every` updates, and `patience` counts checks
        # without improvement. Once per epoch was too coarse (PLAN.md D14): one epoch is ~700
        # updates over highly redundant windows, and the CNN overfits within the first one.
        self.params = dict(hidden=hidden, kernel_size=kernel_size, dropout=dropout, lr=lr,
                           weight_decay=weight_decay, batch_size=batch_size, max_epochs=max_epochs,
                           patience=patience, eval_every=eval_every)
        self.device = device
        self.seed = seed
        self.net: CausalConvNet | None = None
        self.mean = self.std = None
        self.arch: dict = {}

    def _device(self) -> torch.device:
        if self.device in (None, "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _inputs(self, seq: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        x = torch.cat([seq, static[:, None, :].expand(-1, seq.shape[1], -1)], dim=2)
        return (x - self.mean) / self.std

    def _logits(self, ws: WindowSet, batch: int = 8192) -> torch.Tensor:
        dev = self._device()
        out = []
        self.net.eval()
        with torch.no_grad():
            for i in range(0, len(ws), batch):
                seq = torch.from_numpy(ws.seq[i:i + batch]).to(dev)
                static = torch.from_numpy(ws.static[i:i + batch]).to(dev)
                out.append(self.net(self._inputs(seq, static)).float().cpu())
        return torch.cat(out) if out else torch.zeros(0)

    def fit(self, train: WindowSet, val: WindowSet) -> dict:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = self._device()
        p = self.params

        x_stats = np.concatenate(
            [train.seq.reshape(-1, train.seq.shape[2]),
             np.repeat(train.static, train.H, axis=0)], axis=1)
        self.mean = torch.from_numpy(x_stats.mean(0)).float().to(dev)
        self.std = torch.from_numpy(x_stats.std(0) + 1e-6).float().to(dev)
        del x_stats

        k = auto_kernel_size(train.H) if p["kernel_size"] == "auto" else int(p["kernel_size"])
        self.arch = dict(in_channels=train.seq.shape[2] + train.static.shape[1], hidden=p["hidden"],
                         kernel_size=k, dropout=p["dropout"])
        self.net = CausalConvNet(**self.arch).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])

        seq, static = torch.from_numpy(train.seq), torch.from_numpy(train.static)
        y = torch.from_numpy(train.y.astype(np.float32))
        y_val = torch.from_numpy(val.y.astype(np.float32))
        best_loss, best_state, best_step, wait, step, stop = math.inf, None, 0, 0, 0, False
        eval_every = int(p.get("eval_every", 50))
        for epoch in range(p["max_epochs"]):
            self.net.train()
            order = torch.from_numpy(rng.permutation(len(train)))
            for i in range(0, len(order), p["batch_size"]):
                rows = order[i:i + p["batch_size"]]
                logits = self.net(self._inputs(seq[rows].to(dev), static[rows].to(dev)))
                loss = F.binary_cross_entropy_with_logits(logits, y[rows].to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if step % eval_every:
                    continue
                val_loss = F.binary_cross_entropy_with_logits(self._logits(val), y_val).item()   # sets eval mode
                self.net.train()
                if val_loss < best_loss - 1e-4:
                    best_loss, best_state, best_step, wait = val_loss, copy.deepcopy(self.net.state_dict()), step, 0
                else:
                    wait += 1
                    if wait >= p["patience"]:
                        stop = True
                        break
            if stop:
                break
        if best_state is None:                       # fewer than eval_every updates in total
            best_state, best_step = copy.deepcopy(self.net.state_dict()), step
            best_loss = F.binary_cross_entropy_with_logits(self._logits(val), y_val).item()
        self.net.load_state_dict(best_state)
        self.net.eval()
        n_batches = math.ceil(len(train) / p["batch_size"])
        return {"device": str(dev), "best_step": best_step, "best_epoch": (best_step - 1) // n_batches if best_step else 0,
                "steps_run": step, "val_loss": best_loss, "kernel_size": k}

    def predict_proba(self, ws: WindowSet) -> np.ndarray:
        return torch.sigmoid(self._logits(ws)).numpy().astype(np.float64)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "mean": self.mean.cpu(), "std": self.std.cpu(),
                    "arch": self.arch}, path / "model.pt")
        meta = {"params": self.params, "device": self.device, "seed": self.seed}
        (path / "tcn.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "TCNMonitor":
        path = Path(path)
        meta = json.loads((path / "tcn.json").read_text(encoding="utf-8"))
        monitor = cls(**meta["params"], device=meta["device"], seed=meta["seed"])
        dev = monitor._device()
        state = torch.load(path / "model.pt", map_location=dev, weights_only=True)
        monitor.arch = state["arch"]
        monitor.net = CausalConvNet(**monitor.arch).to(dev)
        monitor.net.load_state_dict(state["state_dict"])
        monitor.net.eval()
        monitor.mean, monitor.std = state["mean"].to(dev), state["std"].to(dev)
        return monitor
