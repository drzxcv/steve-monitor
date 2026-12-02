"""Slide-sized figures for slides 7-13 (run inside WSL from the repo root):

    python presentation/make_slide_figures.py     # -> presentation/assets/slide11_errors_logs.png

Same data and colors as the paper's Figure 5 (scripts/make_paper_figures.py), but only the logs
task, two panels, and fonts large enough to read on a projector.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_paper_figures import (AXIS, GRID, INK, INK2, MODEL_COLORS, MODEL_NAMES, MUTED,  # noqa: E402
                                load_predictions, trial_rows)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 13,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def main() -> None:
    edges = np.arange(-600, 601, 50)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.0), sharey=True)
    for ax, sc in zip(axes, ("equipped", "forest")):
        pred, info = load_predictions(sc, "long")
        keys = sorted({(str(a), int(b)) for a, b in zip(pred["task"], pred["seed"]) if str(a) == "logs"})
        for kind in ("xgb", "tcn"):
            err_sum, err_n = np.zeros(len(centers)), np.zeros(len(centers))
            for seed_i in (0, 1, 2):
                name = f"{kind}_history_seed{seed_i}"
                thr = info["monitors"][name]["threshold"]
                for tk, sd in keys:
                    rows = trial_rows(pred, tk, sd)
                    y, yhat = pred["y"][rows], pred[f"p_{name}"][rows] >= thr
                    if not y.any():
                        continue
                    rel = np.arange(len(y)) - int(np.argmax(y))
                    b = np.digitize(rel, edges) - 1
                    ok = (b >= 0) & (b < len(centers))
                    np.add.at(err_sum, b[ok], (yhat != y)[ok])
                    np.add.at(err_n, b[ok], 1)
            ax.plot(centers, err_sum / np.maximum(err_n, 1), color=MODEL_COLORS[kind], linewidth=2.4,
                    marker="o", markersize=4, label=MODEL_NAMES[kind])
        ax.axvline(0, color=MUTED, linewidth=1.2)
        ax.text(-20, 0.97, "← false alarms", ha="right", va="top", color=INK2, fontsize=11)
        ax.text(20, 0.97, "misses →", ha="left", va="top", color=INK2, fontsize=11)
        ax.set_title(f"Logs, {sc} scenario", loc="left", fontsize=14, fontweight="bold", color=INK)
        ax.set_ylim(0, 1)
        ax.set_xlim(-600, 600)
        ax.set_xticks([-600, -300, 0, 300, 600])
        ax.set_xlabel("Steps from the 4th log")
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Share of steps wrong")
    axes[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=12)
    fig.tight_layout(w_pad=1.5)
    out = ROOT / "presentation" / "assets" / "slide11_errors_logs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
