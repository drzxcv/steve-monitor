"""Figures for the paper (paper/figures/*.pdf), from tracked results plus local test predictions.

The paper presents two scenarios: "equipped" (results/main_study, the masked-inputs-pilot branch)
and "forest" (this branch), with a 24 s window in both and a 1.6 s window in the forest scenario.

    python scripts/make_paper_figures.py                # all figures
    python scripts/make_paper_figures.py results traces # some of them

Inputs:
  results/main_study/*.csv           main study (Chase), copied from masked-inputs-pilot @ c04f0c1
  results/{main,matched}_results_test.json, results/leakage_probe_pilot.json, results/replication_trials.csv
  runs/{main,matched}/predictions_test.npz      (local; scripts/export_predictions.py) for traces and errors
  data/trials/                                   (local) item counts for the trace figure

Colors are validated categorical slots (dataviz palette): analyses blue / orange / aqua with
marker shapes as a second channel; models violet (XGBoost) / green (CNN); neutral ink otherwise.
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

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SHADE = "#efeeea"
ANALYSES = [  # key, legend label, color, marker. The paper presents two scenarios (equipped, forest)
    ("main_study", "Equipped, 24 s window", "#2a78d6", "o"),       # results/main_study (branch masked-inputs-pilot)
    ("matched", "Forest, 24 s window", "#eb6834", "s"),            # runs/matched
    ("ours", "Forest, 1.6 s window", "#1baf7a", "D"),              # runs/main
]
MODEL_COLORS = {"xgb": "#6250d6", "tcn": "#008300"}
MODEL_NAMES = {"xgb": "XGBoost", "tcn": "CNN"}
MONITORS = [("time", "Time rule"), ("xgb_latest", "XGBoost, latest"), ("xgb_history", "XGBoost, history"),
            ("tcn_latest", "CNN, latest"), ("tcn_history", "CNN, history")]
THEIR_GROUP = {"time": "time", "xgb_latest": "xgb_h1", "xgb_history": "xgb_h16",
               "tcn_latest": "cnn_h1", "tcn_history": "cnn_h16"}
DIFFS = [("cnn_minus_xgb_history", "CNN − XGBoost\n(history)", "xgb_h16 - cnn_h16", -1),
         ("xgb_history_minus_latest", "XGBoost:\nhistory − latest", "xgb_h16 - xgb_h1", 1),
         ("cnn_history_minus_latest", "CNN:\nhistory − latest", "cnn_h16 - cnn_h1", 1),
         ("xgb_history_minus_time", "XGBoost history\n− time rule", "xgb_h16 - time", 1),
         ("cnn_history_minus_time", "CNN history\n− time rule", "cnn_h16 - time", 1)]
FULL_W, HALF_W = 6.5, 3.15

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


# --- data -------------------------------------------------------------------------------------

def main_study():
    groups = {}
    with open(RES / "main_study" / "test_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = groups.setdefault(r["group"], {"macro": [], "logs": [], "dirt": []})
            for k, col in (("macro", "test_macro_f1"), ("logs", "logs_f1"), ("dirt", "dirt_f1")):
                g[k].append(float(r[col]))
    rows = {k: {"mean": np.mean(v["macro"]), "f1": {t: np.mean(v[t]) for t in ("logs", "dirt")}} for k, v in groups.items()}
    diffs = {}
    with open(RES / "main_study" / "test_comparisons.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = (float(r["estimate"]), float(r["lo"]), float(r["hi"]))
            if r["quantity"] in rows:
                rows[r["quantity"]]["ci"] = vals[1:]
            else:
                diffs[r["quantity"]] = vals
    return rows, diffs


def replication(run):
    return json.loads((RES / f"{'main' if run == 'ours' else 'matched'}_results_test.json").read_text(encoding="utf-8"))


def macro(analysis, monitor):
    """(mean, lo, hi) test macro-F1 of one monitor in one analysis."""
    if analysis == "main_study":
        r = main_study()[0][THEIR_GROUP[monitor]]
        return r["mean"], *r["ci"]
    r = replication(analysis)["rows"][monitor]
    return r["macro_f1_mean"], *r["macro_f1_ci"]


def diff(analysis, key, their_key, sign):
    if analysis == "main_study":
        est, lo, hi = main_study()[1][their_key]
        lo, hi = sorted((sign * lo, sign * hi))
        return sign * est, lo, hi
    p = replication(analysis)["paired"][key]
    return p["diff"], *p["ci"]


def task_f1(analysis, monitor):
    if analysis == "main_study":
        return main_study()[0][THEIR_GROUP[monitor]]["f1"]
    return replication(analysis)["rows"][monitor]["f1_mean"]


# --- figures ----------------------------------------------------------------------------------

def dot_whisker(ax, rows, values, xlabel, zero=None, filled_if_excludes_zero=False):
    """Rows top to bottom; one point + interval per analysis, offset within the row."""
    offsets = np.linspace(0.24, -0.24, len(ANALYSES))
    for (key, label, color, marker), off in zip(ANALYSES, offsets):
        for i, row in enumerate(rows):
            est, lo, hi = values(key, row)
            y = len(rows) - 1 - i + off
            ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
            filled = not filled_if_excludes_zero or lo > 0 or hi < 0
            ax.plot(est, y, marker=marker, markersize=5.5, color=color, markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=1.3, linestyle="none", zorder=3,
                    label=label if i == 0 else None)
    if zero is not None:
        ax.axvline(zero, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_xlabel(xlabel)
    style(ax, "x")


def analysis_legend(target, **kw):
    """Legend with filled markers for the three analyses (independent of how the marks are filled)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=m, markersize=5.5, linewidth=1.6, label=l) for _, l, c, m in ANALYSES]
    target.legend(handles=handles, loc="lower center", ncol=3, handletextpad=0.4, columnspacing=1.6, **kw)


def fig_results():
    fig, ax = plt.subplots(figsize=(FULL_W, 2.9))
    rows = [m for m, _ in MONITORS]
    dot_whisker(ax, rows, lambda a, m: macro(a, m), "Test macro-F1 (mean of 3 seeds, 95% world-bootstrap interval)")
    ax.set_yticklabels([n for _, n in MONITORS][::-1])
    ax.set_xlim(0.38, 0.85)
    analysis_legend(ax, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_results")


def fig_differences():
    fig, ax = plt.subplots(figsize=(FULL_W, 3.3))
    lookup = {d[0]: d for d in DIFFS}
    dot_whisker(ax, list(lookup), lambda a, key: diff(a, key, lookup[key][2], lookup[key][3]),
                "Paired difference in test macro-F1 (95% interval; filled marker = interval excludes 0)",
                zero=0.0, filled_if_excludes_zero=True)
    ax.set_yticklabels([d[1] for d in DIFFS][::-1])
    analysis_legend(ax, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_differences")


def fig_history_by_task():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.75), sharey=True)
    offsets = np.linspace(0.22, -0.22, len(ANALYSES))
    for ax, task in zip(axes, ("logs", "dirt")):
        for (key, label, color, marker), off in zip(ANALYSES, offsets):
            for i, kind in enumerate(("xgb", "tcn")):
                gain = task_f1(key, f"{kind}_history")[task] - task_f1(key, f"{kind}_latest")[task]
                y = 1 - i + off
                ax.plot([0, gain], [y, y], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
                ax.plot(gain, y, marker=marker, markersize=5.5, color=color, linestyle="none", zorder=3,
                        label=label if (i == 0 and task == "logs") else None)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.set_title(f"{task.capitalize()}")
        ax.set_xlim(-0.02, 0.19)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["CNN", "XGBoost"])
        ax.set_xlabel("Test F1, history − latest frame")
        style(ax, "x")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_history_by_task")


def fig_leakage():
    probe = json.loads((RES / "leakage_probe_pilot.json").read_text(encoding="utf-8"))
    regions = [("hotbar_raw", "Hotbar, unmasked\n(positive control)"), ("hotbar_masked", "Hotbar, masked"),
               ("hand", "Held-item box"), ("toasts", "Toast box")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.9), sharey=True)
    for ax, task in zip(axes, ("logs", "dirt")):
        for i, (key, _) in enumerate(regions):
            a = probe["auroc"][key][task]
            y = len(regions) - 1 - i
            ax.plot([0.5, a], [y, y], color=INK2, linewidth=1.4, solid_capstyle="round", zorder=2)
            ax.plot(a, y, marker="o", markersize=5.5, color=INK2, linestyle="none", zorder=3)
            ax.annotate(f"{a:.2f}", (a, y), xytext=(6 if a >= 0.5 else -6, 0), textcoords="offset points",
                        ha="left" if a >= 0.5 else "right", va="center", color=INK, fontsize=7, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        ax.axvline(0.5, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(probe["rule_auroc"], color=INK, linewidth=0.8, zorder=1)
        ax.text(probe["rule_auroc"] + 0.005, len(regions) - 0.45, "mask if ≥ 0.60", color=INK, fontsize=6.5, va="bottom")
        ax.text(0.495, len(regions) - 0.45, "chance", color=MUTED, fontsize=6.5, va="bottom", ha="right")
        ax.set_title(task.capitalize())
        ax.set_xlim(0.18, 1.08)
        ax.set_ylim(-0.6, len(regions) - 0.1)
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels([r[1] for r in regions][::-1])
        ax.set_xlabel("Out-of-fold AUROC")
        style(ax, "x")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_leakage")


def load_predictions(run):
    path = ROOT / "runs" / run / "predictions_test.npz"
    with np.load(path) as z:
        pred = {k: z[k] for k in z.files}
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return pred, info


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


def fig_traces():
    pred, info = load_predictions("matched")
    trials = list(csv.DictReader(open(RES / "replication_trials.csv", encoding="utf-8")))
    test = [t for t in trials if t["split"] == "test"]

    def pick(task, completed, drops):
        pool = [t for t in test if t["task"] == task and (t["first_completion_step"] != "") == completed
                and (int(t["drop_backs"]) > 0) == drops]
        if not completed:
            return sorted(pool, key=lambda t: int(t["seed"]))[0]
        med = np.median([int(t["first_completion_step"]) for t in pool])
        return min(pool, key=lambda t: (abs(int(t["first_completion_step"]) - med), int(t["seed"])))

    panels = [("Logs, completed", pick("logs", True, False)), ("Dirt, completed", pick("dirt", True, False)),
              ("Dirt, count falls back below 4", pick("dirt", True, True)), ("Logs, never completed", pick("logs", False, False))]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.5), sharex=True, sharey=True)
    for ax, (title, tr) in zip(axes.flat, panels):
        task, seed = tr["task"], int(tr["seed"])
        rows = trial_rows(pred, task, seed)
        t, y = pred["t"][rows], pred["y"][rows]
        ax.fill_between(t, 0, y, step="post", color=SHADE, linewidth=0, zorder=0, label="Label = 1 (completed)")
        steps = ROOT / "data" / "trials" / task / str(seed) / "steps.npz"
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
        tau = info["monitors"]["time"]["tau"][task]
        ax.axvline(tau, color=MUTED, linewidth=0.8, zorder=1, label="Time rule stops")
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


def fig_errors():
    """Where errors happen: per-step error rate against time since the first completion."""
    edges = np.arange(-600, 601, 50)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.3), sharex=True, sharey=True)
    for r, (run, design) in enumerate((("matched", "forest, 24 s window"), ("main", "forest, 1.6 s window"))):
        pred, info = load_predictions(run)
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
            ax.set_title(f"{task.capitalize()}, {design}", fontsize=7.5)
            ax.set_ylim(0, 1.0)
            style(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Steps relative to the first completion")
    fig.supylabel("Share of steps on the wrong side of the threshold", fontsize=8, color=INK2, x=0.005)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    save(fig, "fig_errors")


def fig_completion_times():
    trials = list(csv.DictReader(open(RES / "replication_trials.csv", encoding="utf-8")))
    tau = json.loads((RES / "matched_results_test.json").read_text(encoding="utf-8"))["rows"]["time"]["seeds"][0]["tau"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.8), sharey=True)
    bins = np.arange(0, 1201, 60)
    for ax, task in zip(axes, ("logs", "dirt")):
        tt = [t for t in trials if t["task"] == task]
        fc = [int(t["first_completion_step"]) for t in tt if t["first_completion_step"] != ""]
        ax.hist(fc, bins=bins, color=INK2, edgecolor="white", linewidth=1.0, zorder=2)
        ax.axvline(tau[task], color=INK, linewidth=0.9, zorder=3)
        ax.text(tau[task] + 12, ax.get_ylim()[1] * 0.92, f"time rule τ = {tau[task]}", fontsize=6.5, color=INK, va="top")
        ax.set_title(f"{task.capitalize()}: {len(fc)} of {len(tt)} trials reach 4", fontsize=7.5)
        ax.set_xlabel("First completion step")
        ax.set_xlim(0, 1200)
        style(ax, "y")
    axes[0].set_ylabel("Trials")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_completion_times")


FIGURES = {"results": fig_results, "differences": fig_differences, "history_by_task": fig_history_by_task,
           "leakage": fig_leakage, "traces": fig_traces, "errors": fig_errors, "completion_times": fig_completion_times}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGURES):
        FIGURES[name]()
