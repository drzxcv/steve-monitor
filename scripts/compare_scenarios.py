"""Paired comparison of the two scenarios on their shared test worlds (PLAN.md D15).

    python scripts/compare_scenarios.py            # -> results/scenario_comparison.json (+ printed table)

Both scenarios use the same 250 worlds and splits, so test worlds can be resampled jointly: one
bootstrap draw picks a multiset of worlds and scores every monitor of both scenarios on it.
Reported per design (24 s, 1.6 s window):
  - macro-F1 forest - equipped, per monitor;
  - interaction: delta_history(forest) - delta_history(equipped), per model, where
    delta_history = macro-F1(history) - macro-F1(latest); per task as a secondary output.
Inputs: runs/<run>/predictions_test.npz and .json (scripts/export_predictions.py), i.e. the
frozen monitors' probabilities and their val-chosen thresholds. Nothing is selected here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.bootstrap import resample_worlds  # noqa: E402
from steve_monitor.metrics import f1_from_counts  # noqa: E402

RUNS = {("forest", "long"): "matched", ("forest", "short"): "main",
        ("equipped", "long"): "equipped_long", ("equipped", "short"): "equipped_short"}
TASKS = ("dirt", "logs")
MONITORS = ("xgb_latest", "xgb_history", "tcn_latest", "tcn_history")
N_BOOT, BOOT_SEED, LEVEL = 2000, 20261125, 0.95


def world_counts(run: str, worlds: list[int]) -> dict[str, list[np.ndarray]]:
    """monitor -> one [n_worlds, n_tasks, 3] (tp, fp, fn) array per training seed (time rule: one)."""
    path = ROOT / "runs" / run / "predictions_test.npz"
    with np.load(path) as z:
        pred = {k: z[k] for k in z.files}
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    widx = {w: i for i, w in enumerate(worlds)}
    rows_w = np.array([widx[int(s)] for s in pred["seed"]])
    rows_t = np.array([TASKS.index(str(t)) for t in pred["task"]])
    y = pred["y"].astype(bool)

    def counts(yhat):
        out = np.zeros((len(worlds), len(TASKS), 3))
        for k, m in enumerate((y & yhat, ~y & yhat, y & ~yhat)):
            np.add.at(out[:, :, k], (rows_w[m], rows_t[m]), 1)
        return out

    tau = info["monitors"]["time"]["tau"]          # the time rule decides t >= tau[task], as evaluate.py does
    res = {"time": [counts(pred["t"] >= np.array([tau[str(t)] for t in pred["task"]]))]}
    for mon in MONITORS:
        res[mon] = [counts(pred[f"p_{name}"] >= info["monitors"][name]["threshold"])
                    for name in sorted(info["monitors"]) if name.startswith(mon + "_seed")]
    return res


def replicate_f1(seed_counts: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """[n_boot, n_tasks] per-task F1 per bootstrap draw, averaged over training seeds."""
    return np.mean([f1_from_counts(np.einsum("bw,wkc->bkc", weights, c)) for c in seed_counts], axis=0)


def summary(draws: np.ndarray, point: float) -> dict:
    lo, hi = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return {"diff": round(float(point), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "p_le_0": round(float(np.mean(draws <= 0)), 4)}


def main() -> None:
    splits = json.loads((ROOT / "configs" / "splits.json").read_text(encoding="utf-8"))
    worlds = sorted(int(w) for w in splits["test"])
    weights = resample_worlds(len(worlds), N_BOOT, BOOT_SEED)
    full = np.ones((1, len(worlds)))                       # the observed sample, for point estimates
    out = {"n_boot": N_BOOT, "seed": BOOT_SEED, "level": LEVEL, "n_worlds": len(worlds), "designs": {}}
    for design in ("long", "short"):
        f1 = {sc: {m: (replicate_f1(c, weights), replicate_f1(c, full)[0])
                   for m, c in world_counts(RUNS[(sc, design)], worlds).items()}
              for sc in ("forest", "equipped")}
        d = out["designs"][design] = {"forest_minus_equipped": {}, "interaction": {}, "interaction_by_task": {}}
        for m in ("time",) + MONITORS:
            d["forest_minus_equipped"][m] = summary(f1["forest"][m][0].mean(1) - f1["equipped"][m][0].mean(1),
                                                    f1["forest"][m][1].mean() - f1["equipped"][m][1].mean())
        for model in ("xgb", "tcn"):
            gain = {sc: (f1[sc][f"{model}_history"][0] - f1[sc][f"{model}_latest"][0],
                         f1[sc][f"{model}_history"][1] - f1[sc][f"{model}_latest"][1]) for sc in f1}
            d["interaction"][model] = summary(gain["forest"][0].mean(1) - gain["equipped"][0].mean(1),
                                              gain["forest"][1].mean() - gain["equipped"][1].mean())
            d["interaction_by_task"][model] = {t: summary(gain["forest"][0][:, k] - gain["equipped"][0][:, k],
                                                          gain["forest"][1][k] - gain["equipped"][1][k])
                                               for k, t in enumerate(TASKS)}
    path = ROOT / "results" / "scenario_comparison.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for design, d in out["designs"].items():
        print(f"== {design} window: macro-F1 forest - equipped")
        for m, s in d["forest_minus_equipped"].items():
            print(f"   {m:12s} {s['diff']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]")
        print("   interaction, history gain forest - equipped:")
        for model, s in d["interaction"].items():
            by = ", ".join(f"{t} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
                           for t, v in d["interaction_by_task"][model].items())
            print(f"   {model:4s} {s['diff']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]   by task: {by}")
    print("wrote", path)


if __name__ == "__main__":
    main()
