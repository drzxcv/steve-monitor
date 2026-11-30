"""Figures for the paper (paper/figures/*.pdf): one pipeline, two scenarios (PLAN.md D15).

    python scripts/make_paper_figures.py                # all figures
    python scripts/make_paper_figures.py results traces # some of them

Inputs (tracked unless noted):
  results/{equipped,forest}_{long,short}_test.json   evaluate.py output per scenario and design
  results/leakage_probe_{equipped,forest}.json        pilot leakage probes
  results/{equipped,forest}_trials.csv                per-trial outcomes (written here from data/ if present)
  runs/<run>/predictions_test.npz (local)             scripts/export_predictions.py, for traces and errors
  data/... (local)                                    item counts and actions for traces and the trial tables

Colors are validated categorical slots (dataviz palette): scenarios blue (equipped) and orange
(forest), with marker shapes as a second channel; models violet (XGBoost) and green (CNN).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SHADE = "#efeeea"
SCENARIOS = [("equipped", "Equipped scenario", "#2a78d6", "o"), ("forest", "Forest scenario", "#eb6834", "s")]
DESIGNS = [("long", "24 s window"), ("short", "1.6 s window")]
RUNS = {("forest", "long"): "matched", ("forest", "short"): "main",
        ("equipped", "long"): "equipped_long", ("equipped", "short"): "equipped_short"}
DATA_ROOTS = {"forest": ROOT / "data", "equipped": ROOT / "data" / "equipped"}
MODEL_COLORS = {"xgb": "#6250d6", "tcn": "#008300"}
MODEL_NAMES = {"xgb": "XGBoost", "tcn": "CNN"}
MONITORS = [("time", "Time rule"), ("xgb_latest", "XGBoost, latest"), ("xgb_history", "XGBoost, history"),
            ("tcn_latest", "CNN, latest"), ("tcn_history", "CNN, history")]
DIFFS = [("cnn_minus_xgb_history", "CNN − XGBoost\n(history)"),
         ("xgb_history_minus_latest", "XGBoost:\nhistory − latest"),
         ("cnn_history_minus_latest", "CNN:\nhistory − latest"),
         ("xgb_history_minus_time", "XGBoost history\n− time rule"),
         ("cnn_history_minus_time", "CNN history\n− time rule")]
FULL_W = 6.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlesize": 8.5,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": False, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150,
})


def style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(grid_axis != "x")
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def scenario_legend(target, **kw):
    handles = [Line2D([], [], color=c, marker=m, markersize=5.5, linewidth=1.6, label=l) for _, l, c, m in SCENARIOS]
    target.legend(handles=handles, loc="lower center", ncol=len(SCENARIOS), handletextpad=0.4, columnspacing=1.8, **kw)


# --- data -------------------------------------------------------------------------------------

def result(scenario, design):
    return json.loads((RES / f"{scenario}_{design}_test.json").read_text(encoding="utf-8"))


def trial_table(scenario):
    """Per-trial outcomes; rebuilt from data/ when present (attack steps need the recordings)."""
    path = RES / f"{scenario}_trials.csv"
    trials_dir = DATA_ROOTS[scenario] / "trials"
    if trials_dir.exists():
        splits = json.loads((ROOT / "configs" / "splits.json").read_text(encoding="utf-8"))
        rows = []
        for split in ("train", "val", "test"):
            for task in ("logs", "dirt"):
                for s in splits[split]:
                    d = trials_dir / task / str(s)
                    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                    fc = m["first_completion_step"]
                    with np.load(d / "steps.npz") as z:
                        attack = z["actions"][:, m["action_columns"].index("attack")]
                    rows.append({"task": task, "seed": s, "split": split, "first_completion_step": "" if fc is None else fc,
                                 "drop_backs": m["drop_backs"], "positive_fraction": round(m["positive_fraction"], 4),
                                 "attack_steps_to_target": "" if fc is None else int(attack[:fc].sum())})
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_predictions(scenario, design):
    path = ROOT / "runs" / RUNS[(scenario, design)] / "predictions_test.npz"
    with np.load(path) as z:
        pred = {k: z[k] for k in z.files}
    return pred, json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def trial_rows(pred, task, seed):
    rows = np.flatnonzero((pred["task"] == task) & (pred["seed"] == seed))
    return rows[np.argsort(pred["t"][rows])]


def stop_step(p, thr, k):
    run = 0
    for t, hit in enumerate(p >= thr):
        run = run + 1 if hit else 0
        if run >= k:
            return t
    return None


# --- figures ----------------------------------------------------------------------------------

def dot_whisker(ax, rows, values, filled_if_excludes_zero=False):
    offsets = np.linspace(0.16, -0.16, len(SCENARIOS))
    for (key, label, color, marker), off in zip(SCENARIOS, offsets):
        for i, row in enumerate(rows):
            est, lo, hi = values(key, row)
            y = len(rows) - 1 - i + off
            ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
            filled = not filled_if_excludes_zero or lo > 0 or hi < 0
            ax.plot(est, y, marker=marker, markersize=5.5, color=color, markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=1.3, linestyle="none", zorder=3)
    ax.set_yticks(range(len(rows)))
    style(ax, "x")


def fig_results():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7), sharey=True)
    for ax, (design, dlabel) in zip(axes, DESIGNS):
        def values(sc, m):
            r = result(sc, design)["rows"][m]
            return r["macro_f1_mean"], *r["macro_f1_ci"]
        dot_whisker(ax, [m for m, _ in MONITORS], values)
        ax.set_yticklabels([n for _, n in MONITORS][::-1])
        ax.set_title(dlabel)
        ax.set_xlim(0.32, 0.86)
        ax.set_xlabel("Test macro-F1")
    scenario_legend(fig, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(w_pad=2.0, rect=(0, 0, 1, 0.94))
    save(fig, "fig_results")


def fig_differences():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.2), sharey=True)
    for ax, (design, dlabel) in zip(axes, DESIGNS):
        def values(sc, key):
            p = result(sc, design)["paired"][key]
            return p["diff"], *p["ci"]
        dot_whisker(ax, [d for d, _ in DIFFS], values, filled_if_excludes_zero=True)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.set_yticklabels([l for _, l in DIFFS][::-1])
        ax.set_title(dlabel)
        ax.set_xlabel("Paired difference in test macro-F1")
    scenario_legend(fig, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(w_pad=2.0, rect=(0, 0, 1, 0.94))
    save(fig, "fig_differences")


def fig_history_by_task():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.7), sharey=True)
    offsets = np.linspace(0.16, -0.16, len(SCENARIOS))
    for ax, task in zip(axes, ("logs", "dirt")):
        for (sc, label, color, marker), off in zip(SCENARIOS, offsets):
            rows = result(sc, "long")["rows"]
            for i, kind in enumerate(("xgb", "tcn")):
                gain = rows[f"{kind}_history"]["f1_mean"][task] - rows[f"{kind}_latest"]["f1_mean"][task]
                y = 1 - i + off
                ax.plot([0, gain], [y, y], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
                ax.plot(gain, y, marker=marker, markersize=5.5, color=color, linestyle="none", zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.set_title(task.capitalize())
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["CNN", "XGBoost"])
        ax.set_xlabel("Test F1, history − latest (24 s window)")
        style(ax, "x")
    lo = min(a.get_xlim()[0] for a in axes)
    hi = max(a.get_xlim()[1] for a in axes)
    for ax in axes:
        ax.set_xlim(min(lo, -0.02), hi)
    scenario_legend(fig, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.93))
    save(fig, "fig_history_by_task")


def fig_leakage():
    regions = [("hotbar_raw", "Hotbar, unmasked\n(positive control)"), ("hotbar_masked", "Hotbar, masked"),
               ("hand", "Held-item box"), ("toasts", "Toast box")]
    probes = {sc: json.loads((RES / f"leakage_probe_{sc}.json").read_text(encoding="utf-8")) for sc, *_ in SCENARIOS}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0), sharey=True)
    offsets = np.linspace(0.16, -0.16, len(SCENARIOS))
    for ax, task in zip(axes, ("logs", "dirt")):
        for (sc, label, color, marker), off in zip(SCENARIOS, offsets):
            for i, (key, _) in enumerate(regions):
                a = probes[sc]["auroc"][key][task]
                y = len(regions) - 1 - i + off
                ax.plot([0.5, a], [y, y], color=color, linewidth=1.4, solid_capstyle="round", zorder=2)
                ax.plot(a, y, marker=marker, markersize=5, color=color, linestyle="none", zorder=3)
        rule = probes["forest"]["rule_auroc"]
        ax.axvline(0.5, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(rule, color=INK, linewidth=0.8, zorder=1)
        ax.text(rule + 0.005, len(regions) - 0.45, "mask if ≥ 0.60", color=INK, fontsize=6.5, va="bottom")
        ax.text(0.495, len(regions) - 0.45, "chance", color=MUTED, fontsize=6.5, va="bottom", ha="right")
        ax.set_title(task.capitalize())
        ax.set_xlim(0.18, 1.04)
        ax.set_ylim(-0.6, len(regions) - 0.1)
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels([r[1] for r in regions][::-1])
        ax.set_xlabel("Out-of-fold AUROC")
        style(ax, "x")
    scenario_legend(fig, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.93))
    save(fig, "fig_leakage")


def fig_errors():
    """Per-step error rate of the history monitors against time since the first completion (24 s window)."""
    edges = np.arange(-600, 601, 50)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.3), sharex=True, sharey=True)
    for r, (sc, slabel, *_ ) in enumerate(SCENARIOS):
        pred, info = load_predictions(sc, "long")
        keys = sorted({(str(a), int(b)) for a, b in zip(pred["task"], pred["seed"])})
        for c, task in enumerate(("logs", "dirt")):
            ax = axes[r, c]
            notes = []
            for kind in ("xgb", "tcn"):
                err_sum, err_n, fp_never = np.zeros(len(centers)), np.zeros(len(centers)), []
                for seed_i in (0, 1, 2):
                    name = f"{kind}_history_seed{seed_i}"
                    thr = info["monitors"][name]["threshold"]
                    for tk, sd in keys:
                        if tk != task:
                            continue
                        rows = trial_rows(pred, tk, sd)
                        y, yhat = pred["y"][rows], pred[f"p_{name}"][rows] >= thr
                        if not y.any():
                            fp_never.append(yhat.mean())
                            continue
                        rel = np.arange(len(y)) - int(np.argmax(y))
                        b = np.digitize(rel, edges) - 1
                        ok = (b >= 0) & (b < len(centers))
                        np.add.at(err_sum, b[ok], (yhat != y)[ok])
                        np.add.at(err_n, b[ok], 1)
                rate = np.where(err_n > 0, err_sum / np.maximum(err_n, 1), np.nan)
                ax.plot(centers, rate, color=MODEL_COLORS[kind], linewidth=1.6, marker="o", markersize=2.8,
                        label=MODEL_NAMES[kind] if (r == 0 and c == 0) else None, zorder=2)
                notes.append(f"{MODEL_NAMES[kind]} {np.mean(fp_never):.0%}")
            ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
            ax.text(-15, 0.97, "← false alarms", color=INK2, fontsize=6.5, va="top", ha="right")
            ax.text(15, 0.97, "missed completions →", color=INK2, fontsize=6.5, va="top", ha="left")
            ax.text(-590, 0.82, "Trials that never complete,\nshare of steps called done:\n" + "\n".join(notes),
                    color=INK2, fontsize=6.2, va="top", ha="left")
            ax.set_title(f"{task.capitalize()}, {slabel.lower()}", fontsize=7.5)
            ax.set_ylim(0, 1.0)
            style(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Steps relative to the first completion")
    fig.supylabel("Share of steps on the wrong side of the threshold", fontsize=8, color=INK2, x=0.005)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    save(fig, "fig_errors")


def fig_traces():
    """Two test trials per scenario (24 s window, seed 0), picked by a fixed rule."""
    def pick(trials, task, drops):
        pool = [t for t in trials if t["split"] == "test" and t["task"] == task and t["first_completion_step"] != ""
                and (int(t["drop_backs"]) > 0) == drops]
        med = np.median([int(t["first_completion_step"]) for t in pool])
        return min(pool, key=lambda t: (abs(int(t["first_completion_step"]) - med), int(t["seed"])))

    tables = {sc: trial_table(sc) for sc, *_ in SCENARIOS}
    panels = [("equipped", pick(tables["equipped"], "logs", False), "Equipped, logs"),
              ("forest", pick(tables["forest"], "logs", False), "Forest, logs"),
              ("equipped", pick(tables["equipped"], "dirt", False), "Equipped, dirt"),
              ("forest", pick(tables["forest"], "dirt", True), "Forest, dirt, count falls back")]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.5), sharex=True, sharey=True)
    for ax, (sc, tr, title) in zip(axes.T.flat, panels):
        pred, info = load_predictions(sc, "long")
        task, seed = tr["task"], int(tr["seed"])
        rows = trial_rows(pred, task, seed)
        t, y = pred["t"][rows], pred["y"][rows]
        ax.fill_between(t, 0, y, step="post", color=SHADE, linewidth=0, zorder=0, label="Label = 1 (completed)")
        steps = DATA_ROOTS[sc] / "trials" / task / str(seed) / "steps.npz"
        if steps.exists() and int(tr["drop_backs"]) > 0:
            with np.load(steps) as s:
                below = (s["target_count"] < 4) & (y == 1)
            ax.fill_between(t, 0, below.astype(float), step="post", facecolor="none", edgecolor=AXIS,
                            hatch="////", linewidth=0, zorder=0, label="Count back below 4")
        for kind in ("xgb", "tcn"):
            name = f"{kind}_history_seed0"
            p, m = pred[f"p_{name}"][rows], info["monitors"][name]
            ax.plot(t, p, color=MODEL_COLORS[kind], linewidth=0.9, zorder=2, label=f"{MODEL_NAMES[kind]} p(completed)")
            s = stop_step(p, m["threshold"], m["k"])
            if s is not None:
                ax.plot(s, 1.04, marker="v", markersize=6, color=MODEL_COLORS[kind], clip_on=False, zorder=4,
                        linestyle="none", label=f"{MODEL_NAMES[kind]} stops")
        ax.axvline(info["monitors"]["time"]["tau"][task], color=MUTED, linewidth=0.8, zorder=1, label="Time rule stops")
        ax.set_title(f"{title}  (world {seed})", fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(0, 1199)
        style(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Step (20 per second)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Probability")
    found = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            found.setdefault(l, h)
    order = ["Label = 1 (completed)", "Count back below 4", "XGBoost p(completed)", "CNN p(completed)",
             "XGBoost stops", "CNN stops", "Time rule stops"]
    labels = [l for l in order if l in found]
    fig.legend([found[l] for l in labels], labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4,
               handletextpad=0.4, columnspacing=1.2, fontsize=7)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    save(fig, "fig_traces")


def fig_dynamics():
    """How completion unfolds in each scenario: first-completion steps, and attack steps to four logs."""
    tables = {sc: trial_table(sc) for sc, *_ in SCENARIOS}
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.0))
    panels = [("logs", "first_completion_step", "Logs: step of the 4th log"),
              ("dirt", "first_completion_step", "Dirt: step of the 4th dirt"),
              ("logs", "attack_steps_to_target", "Logs: attack steps before the 4th log")]
    for ax, (task, col, title) in zip(axes, panels):
        for sc, label, color, marker in SCENARIOS:
            rows = [t for t in tables[sc] if t["task"] == task]
            vals = np.sort([int(t[col]) for t in rows if t[col] != ""])
            share = np.arange(1, len(vals) + 1) / len(rows)          # share of ALL trials, so never-completed show
            ax.step(np.concatenate([[0], vals]), np.concatenate([[0], share]), where="post", color=color,
                    linewidth=1.6, label=label)
        if col == "attack_steps_to_target":       # least attack steps for 4 logs: ~30 per log with an axe, ~60 by hand
            for x, label, y in ((120, "axe minimum", 0.97), (240, "bare-hand minimum", 0.86)):
                ax.axvline(x, color=MUTED, linewidth=0.8, zorder=1)
                ax.text(x + 12, y, label, color=MUTED, fontsize=6.2, va="top", zorder=3,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(0, 1200)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Steps")
        style(ax, "y")
    axes[0].set_ylabel("Share of trials")
    scenario_legend(fig, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.93))
    save(fig, "fig_dynamics")


FIGURES = {"results": fig_results, "differences": fig_differences, "history_by_task": fig_history_by_task,
           "leakage": fig_leakage, "errors": fig_errors, "traces": fig_traces, "dynamics": fig_dynamics}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGURES):
        FIGURES[name]()
