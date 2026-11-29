"""Diagnostic for PLAN.md D14: the CNN's val BCE and val macro-F1 every 50 updates. Uses val only.

  python scripts/diagnose_cnn_early_stopping.py [config] [H] [lr]    # default: configs/monitors.yaml, history H, 1e-3

Needs a trained run (it reuses that run's PCA projector). Prints one line per 50 updates for 3 epochs.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.data import FeatureProjector  # noqa: E402
from steve_monitor.metrics import select_threshold  # noqa: E402
from steve_monitor.models.tcn import CausalConvNet, auto_kernel_size  # noqa: E402
from steve_monitor.pipeline import _windows, load_config, task_protocol  # noqa: E402
from steve_monitor.data import load_split  # noqa: E402
from steve_monitor.splits import load_splits  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/monitors.yaml")
H = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["history_lengths"]["history"]
lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
names, T_max = task_protocol(cfg)
splits = load_splits(Path(cfg["splits"]))
tr = load_split(cfg["data_root"], cfg["encoder"], "train", splits, names)
va = load_split(cfg["data_root"], cfg["encoder"], "val", splits, names)
proj = FeatureProjector.load(Path(cfg["runs_dir"]) / cfg["run_name"] / "projector.pkl")
cfg = {**cfg, "history_lengths": {"latest": 1, "history": H}}
trw, vaw = _windows(cfg, tr, proj, names, T_max)[H], _windows(cfg, va, proj, names, T_max)[H]
dev = torch.device("cuda")
x = np.concatenate([trw.seq.reshape(-1, trw.seq.shape[2]), np.repeat(trw.static, H, axis=0)], axis=1)
mean, std = torch.tensor(x.mean(0)).float().to(dev), torch.tensor(x.std(0) + 1e-6).float().to(dev)
del x


def inputs(s, st):
    return (torch.cat([s, st[:, None, :].expand(-1, s.shape[1], -1)], 2) - mean) / std


torch.manual_seed(0)
net = CausalConvNet(trw.seq.shape[2] + trw.static.shape[1], 64, auto_kernel_size(H), dropout=0.1).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
seq, static, y = torch.from_numpy(trw.seq), torch.from_numpy(trw.static), torch.from_numpy(trw.y.astype(np.float32))
vs, vst, vy = torch.from_numpy(vaw.seq), torch.from_numpy(vaw.static), vaw.y


def val_eval():
    net.eval()
    with torch.no_grad():
        lg = torch.cat([net(inputs(vs[i:i + 8192].to(dev), vst[i:i + 8192].to(dev))).cpu() for i in range(0, len(vs), 8192)])
    net.train()
    p = torch.sigmoid(lg).numpy()
    bce = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(vy.astype(np.float32))).item()
    thr, f1 = select_threshold(vy, p, vaw.index["task"], names)
    return bce, f1, thr


rng = np.random.default_rng(0)
step = 0
print(f"H={H} lr={lr} train windows {len(trw)}, val {len(vaw)}; batches/epoch {math.ceil(len(trw) / 512)}")
for epoch in range(3):
    order = torch.from_numpy(rng.permutation(len(trw)))
    for i in range(0, len(order), 512):
        rows = order[i:i + 512]
        loss = F.binary_cross_entropy_with_logits(net(inputs(seq[rows].to(dev), static[rows].to(dev))), y[rows].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 50 == 0:
            bce, f1, thr = val_eval()
            print(f"epoch {epoch} step {step:5d}: train {loss.item():.3f}  val BCE {bce:.4f}  val macro-F1 {f1:.3f} (thr {thr:.3f})", flush=True)
