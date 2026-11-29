"""Training and evaluation driven by configs/monitors.yaml (used by scripts/train.py and scripts/evaluate.py).

train():    PCA on train worlds; each model's configs at each history length, scored on val
            (macro F1 at the val-chosen threshold); the best config per (model, history) is
            retrained with every training seed; thresholds and the stopping k come from val.
evaluate(): scores a split (test by default, once) with everything fixed by train().
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from steve_monitor import bootstrap, stopping
from steve_monitor.baselines import TimeOnlyMonitor
from steve_monitor.data import FeatureProjector, WindowSet, build_windows, load_split
from steve_monitor.metrics import evaluate_predictions, per_step_latency, select_threshold
from steve_monitor.models import load_monitor, make_monitor
from steve_monitor.splits import load_splits

MODELS = ("xgb", "tcn")
DISPLAY = {"time": "time-only", "xgb": "XGB", "tcn": "CNN"}
MAX_CONFIGS_PER_MODEL = 6
# Paired world-bootstrap differences (a - b), the same set the main study reports (D13).
PAIRED_DIFFERENCES = {
    "cnn_minus_xgb_history": ("tcn_history", "xgb_history"),
    "xgb_history_minus_latest": ("xgb_history", "xgb_latest"),
    "cnn_history_minus_latest": ("tcn_history", "tcn_latest"),
    "xgb_history_minus_time": ("xgb_history", "time"),
    "cnn_history_minus_time": ("tcn_history", "time"),
}
PAIRED_LABELS = {
    "cnn_minus_xgb_history": "CNN - XGB (history)",
    "xgb_history_minus_latest": "XGB: history - latest",
    "cnn_history_minus_latest": "CNN: history - latest",
    "xgb_history_minus_time": "XGB history - time-only",
    "cnn_history_minus_time": "CNN history - time-only",
}


# --- config -----------------------------------------------------------------------------------

def _merge(base: dict, over: dict) -> dict:
    """`over` on top of `base`: nested dicts merge, everything else (lists included) replaces."""
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(path: Path | str, overrides: Sequence[str] = ()) -> dict:
    """YAML config plus `dotted.key=value` overrides (values parsed as YAML). A `base:` key names a
    config, relative to this one, whose settings this one extends."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def task_protocol(cfg: dict) -> tuple[tuple[str, ...], int]:
    tasks = yaml.safe_load(Path(cfg["tasks"]).read_text(encoding="utf-8"))
    T_max = int(cfg.get("T_max") or tasks["episode_max_steps"])
    return tuple(tasks["tasks"]), T_max


def run_dir(cfg: dict) -> Path:
    return Path(cfg["runs_dir"]) / cfg["run_name"]


def check_config(cfg: dict) -> None:
    hs = cfg["history_lengths"]
    if set(hs) != {"latest", "history"} or hs["latest"] != 1 or hs["history"] <= 1:
        raise ValueError("history_lengths must be {latest: 1, history: H > 1}")
    for kind in MODELS:
        n = len(cfg[kind]["configs"]) * len(hs)
        if n > MAX_CONFIGS_PER_MODEL:
            raise ValueError(f"{kind}: {n} configs (configs x history lengths); the plan allows {MAX_CONFIGS_PER_MODEL}")


def _windows(cfg, trials, projector, task_names, T_max, stride=1) -> dict[int, WindowSet]:
    gap, totals = int(cfg.get("frame_gap", 1)), bool(cfg.get("running_totals", False))
    return {H: build_windows(trials, projector, H, T_max, task_names, stride=stride,
                             frame_gap=gap, running_totals=totals)
            for H in sorted(set(cfg["history_lengths"].values()))}


# --- train -----------------------------------------------------------------------------------

def train(cfg: dict, log: Callable[[str], None] = print) -> Path:
    check_config(cfg)
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    task_names, T_max = task_protocol(cfg)
    splits = load_splits(Path(cfg["splits"]))

    train_trials = load_split(cfg["data_root"], cfg["encoder"], "train", splits, task_names)
    val_trials = load_split(cfg["data_root"], cfg["encoder"], "val", splits, task_names)
    log(f"loaded {len(train_trials)} train and {len(val_trials)} val trials")
    projector = FeatureProjector.fit(train_trials, cfg["pca"]["n_components"], cfg["pca"].get("max_fit_frames"))
    projector.save(out / "projector.pkl")
    train_ws = _windows(cfg, train_trials, projector, task_names, T_max, stride=cfg.get("train_stride", 1))
    val_ws = _windows(cfg, val_trials, projector, task_names, T_max)

    selection: dict = {"time": {}, "xgb": {}, "tcn": {}}
    time_mon = TimeOnlyMonitor(T_max)
    time_mon.fit(train_ws[1], val_ws[1])
    time_mon.save(out / "time_only.json")
    val_seqs = stopping.trial_sequences(val_ws[1].index, np.zeros(len(val_ws[1])), val_ws[1].y)
    selection["time"] = {"tau": time_mon.tau,
                         "val_stopping": stopping.summarize(stopping.replay(
                             stopping.time_only_sequences(val_seqs, time_mon.tau), 0.5, 1))}
    log(f"time-only tau per task: {time_mon.tau}")

    for kind in MODELS:
        for variant, H in cfg["history_lengths"].items():
            candidates = []
            for i, conf in enumerate(cfg[kind]["configs"]):
                params = {**cfg[kind].get("params", {}), **conf, "device": cfg[kind].get("device", "auto")}
                mon, rec = _fit_and_score(kind, params, cfg["selection_seed"], train_ws[H], val_ws[H], task_names)
                rec.update(config=conf, index=i)
                candidates.append((rec, mon))
                log(f"{kind} {variant} (H={H}) config {i} {conf}: val macro-F1 {rec['val_macro_f1']:.3f}")
            best_rec, best_mon = max(candidates, key=lambda c: c[0]["val_macro_f1"])
            params = {**cfg[kind].get("params", {}), **best_rec["config"], "device": cfg[kind].get("device", "auto")}

            seeds = {}
            for seed in cfg["training_seeds"]:
                if seed == cfg["selection_seed"]:
                    mon, rec = best_mon, dict(best_rec)
                else:
                    mon, rec = _fit_and_score(kind, params, seed, train_ws[H], val_ws[H], task_names)
                seqs = stopping.trial_sequences(val_ws[H].index, rec.pop("p_val"), val_ws[H].y)
                rec["k"], rec["val_stopping"] = stopping.choose_k(seqs, rec["threshold"], cfg["stopping_k"])
                mdir = out / "models" / f"{kind}_{variant}" / f"seed{seed}"
                mon.save(mdir)
                monitor_info = {"kind": kind, "variant": variant, "H": H, "seed": seed, "params": params,
                                **{k: v for k, v in rec.items() if k not in ("config", "index")}}
                (mdir / "monitor.json").write_text(json.dumps(monitor_info, indent=1), encoding="utf-8")
                seeds[seed] = {k: rec[k] for k in ("val_macro_f1", "threshold", "k")}
                log(f"  {kind} {variant} seed {seed}: val macro-F1 {rec['val_macro_f1']:.3f}, "
                    f"threshold {rec['threshold']:.3f}, k {rec['k']}")
            selection[kind][variant] = {
                "H": H,
                "candidates": [{k: v for k, v in c[0].items() if k != "p_val"} for c in candidates],
                "selected": best_rec["index"], "seeds": seeds,
            }
    (out / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    log(f"wrote {out}")
    return out


def reselect_stopping(cfg: dict, log: Callable[[str], None] = print) -> dict:
    """Choose k on val again for every saved monitor of a trained run, from cfg["stopping_k"].

    The threshold and the model stay as trained; only k (and its val summary) are rewritten in
    monitor.json and selection.json. Returns the val cost curve per monitor for the report.
    """
    out = run_dir(cfg)
    task_names, T_max = task_protocol(cfg)
    val_trials = load_split(cfg["data_root"], cfg["encoder"], "val", load_splits(Path(cfg["splits"])), task_names)
    val_ws = _windows(cfg, val_trials, FeatureProjector.load(out / "projector.pkl"), task_names, T_max)
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    grid = [int(k) for k in cfg["stopping_k"]]
    curves: dict[str, dict] = {}
    for kind in MODELS:
        for variant, H in cfg["history_lengths"].items():
            for mdir in sorted((out / "models" / f"{kind}_{variant}").glob("seed*")):
                info = json.loads((mdir / "monitor.json").read_text(encoding="utf-8"))
                seqs = stopping.trial_sequences(val_ws[H].index, load_monitor(kind, mdir).predict_proba(val_ws[H]),
                                                val_ws[H].y)
                info["k"], info["val_stopping"] = stopping.choose_k(seqs, info["threshold"], grid)
                (mdir / "monitor.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
                selection[kind][variant]["seeds"][str(info["seed"])]["k"] = info["k"]
                name = f"{kind}_{variant}_seed{info['seed']}"
                curves[name] = {k: stopping.summarize(stopping.replay(seqs, info["threshold"], k)) for k in grid}
                c = curves[name]
                log(f"{name}: k {info['k']}  (premature + miss on val: "
                    + ", ".join(f"{k}: {c[k]['premature_rate'] + c[k]['miss_rate']:.2f}" for k in grid) + ")")
    selection["stopping_k_grid"] = grid
    (out / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    (out / "stopping_curves_val.json").write_text(json.dumps(curves, indent=1), encoding="utf-8")
    return curves


def _fit_and_score(kind, params, seed, train_ws, val_ws, task_names):
    mon = make_monitor(kind, params, seed=seed)
    t0 = time.perf_counter()
    info = mon.fit(train_ws, val_ws)
    p_val = mon.predict_proba(val_ws)
    thr, f1 = select_threshold(val_ws.y, p_val, val_ws.index["task"], task_names)
    rec = {"val_macro_f1": f1, "threshold": thr, "fit": info, "fit_seconds": time.perf_counter() - t0,
           "p_val": p_val}
    return mon, rec


# --- evaluate --------------------------------------------------------------------------------

def evaluate(cfg: dict, split: str = "test", force: bool = False, log: Callable[[str], None] = print) -> dict:
    out = run_dir(cfg)
    results_path = out / f"results_{split}.json"
    if split == "test" and results_path.exists() and not force:
        raise SystemExit(f"{results_path} exists: test is evaluated once (pass --force to overwrite)")
    task_names, T_max = task_protocol(cfg)
    splits = load_splits(Path(cfg["splits"]))
    trials = load_split(cfg["data_root"], cfg["encoder"], split, splits, task_names)
    projector = FeatureProjector.load(out / "projector.pkl")
    ws = _windows(cfg, trials, projector, task_names, T_max)
    worlds = sorted({t.seed for t in trials})
    weights = bootstrap.resample_worlds(len(worlds), cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"])
    level = cfg["bootstrap"].get("level", 0.95)
    tasks = ws[1].index["task"]
    seqs = stopping.trial_sequences(ws[1].index, np.zeros(len(ws[1])), ws[1].y)

    rows: dict[str, dict] = {}
    seed_counts: dict[str, list[np.ndarray]] = {}

    time_mon = TimeOnlyMonitor.load(out / "time_only.json")
    yhat = time_mon.predict(ws[1])
    m = evaluate_predictions(ws[1].y, yhat, time_mon.predict_proba(ws[1]), tasks, task_names)
    one = ws[1].subset(slice(0, 1))
    m["latency_s"] = per_step_latency(lambda: time_mon.predict(one), cfg["latency_calls"])
    m["stopping"] = stopping.summarize(stopping.replay(stopping.time_only_sequences(seqs, time_mon.tau), 0.5, 1))
    m["tau"] = time_mon.tau
    rows["time"] = {"label": "time-only", "H": None, "seeds": [m]}
    seed_counts["time"] = [bootstrap.world_counts(ws[1].y, yhat, ws[1].index, worlds, task_names)]

    for kind in MODELS:
        for variant, H in cfg["history_lengths"].items():
            name = f"{kind}_{variant}"
            per_seed, counts_list = [], []
            for mdir in sorted((out / "models" / name).glob("seed*")):
                info = json.loads((mdir / "monitor.json").read_text(encoding="utf-8"))
                mon = load_monitor(kind, mdir)
                p = mon.predict_proba(ws[H])
                yhat = (p >= info["threshold"]).astype(np.uint8)
                m = evaluate_predictions(ws[H].y, yhat, p, ws[H].index["task"], task_names)
                one = ws[H].subset(slice(0, 1))
                m["latency_s"] = per_step_latency(lambda: mon.predict_proba(one), cfg["latency_calls"])
                trial_p = stopping.trial_sequences(ws[H].index, p, ws[H].y)
                m["stopping"] = stopping.summarize(stopping.replay(trial_p, info["threshold"], info["k"]))
                m.update(seed=info["seed"], threshold=info["threshold"], k=info["k"])
                per_seed.append(m)
                counts_list.append(bootstrap.world_counts(ws[H].y, yhat, ws[H].index, worlds, task_names))
            rows[name] = {"label": f"{DISPLAY[kind]} {variant}", "H": H, "seeds": per_seed}
            seed_counts[name] = counts_list

    for name, row in rows.items():
        macro = [s["macro_f1"] for s in row["seeds"]]
        row["macro_f1_mean"], row["macro_f1_sd"] = float(np.mean(macro)), float(np.std(macro, ddof=1)) if len(macro) > 1 else 0.0
        row["macro_f1_ci"] = list(bootstrap.ci(bootstrap.macro_f1_replicates(seed_counts[name], weights), level))
        row["f1_mean"] = {t: float(np.mean([s["f1"][t] for s in row["seeds"]])) for t in task_names}
        row["brier_mean"] = float(np.mean([s["brier"] for s in row["seeds"]]))
        row["latency_ms_mean"] = 1000 * float(np.mean([s["latency_s"] for s in row["seeds"]]))
        row["stopping_mean"] = {
            k: _mean_or_none([s["stopping"][k] for s in row["seeds"]])
            for k in ("premature_rate", "miss_rate", "timely_rate", "extra_steps_mean", "extra_steps_median")}

    paired = {name: bootstrap.paired_difference(seed_counts[a], seed_counts[b], weights, level)
              for name, (a, b) in PAIRED_DIFFERENCES.items()}
    results = {
        "split": split, "n_worlds": len(worlds), "n_trials": len(trials), "task_names": list(task_names),
        "rows": rows,
        "paired_cnn_minus_xgb_history": paired["cnn_minus_xgb_history"],   # the hypothesis test (D10)
        "paired": paired,
        "bootstrap": {"n_boot": int(len(weights)), "seed": cfg["bootstrap"]["seed"], "level": level},
    }
    results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    log(format_tables(results))
    log(f"wrote {results_path}")
    return results


def _mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def format_tables(results: dict) -> str:
    tn = results["task_names"]
    level = int(round(100 * results["bootstrap"]["level"]))
    head = (f"{'Monitor':<13}{'H':>4}  {'macro-F1 mean ± sd':<20}{f'{level}% world CI':<17}"
            + "".join(f"{'F1 ' + t:>10}" for t in tn) + f"{'Brier':>8}{'ms/step':>9}")
    lines = [f"Main results ({results['split']}: {results['n_worlds']} worlds, {results['n_trials']} trials, "
             f"mean ± sd over training seeds)", head, "-" * len(head)]
    for row in results["rows"].values():
        lo, hi = row["macro_f1_ci"]
        mean_sd = f"{row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f}"
        lines.append(
            f"{row['label']:<13}{(row['H'] or '-'):>4}  {mean_sd:<20}{f'[{lo:.3f}, {hi:.3f}]':<17}"
            + "".join(f"{row['f1_mean'][t]:>10.3f}" for t in tn)
            + f"{row['brier_mean']:>8.3f}{row['latency_ms_mean']:>9.3f}")
    paired = results.get("paired") or {"cnn_minus_xgb_history": results["paired_cnn_minus_xgb_history"]}
    n_boot = next(iter(paired.values()))["n_boot"]
    lines += ["", f"Paired macro-F1 differences ({level}% CI over {n_boot} shared world resamples)"]
    for name, d in paired.items():
        lines.append(f"  {PAIRED_LABELS.get(name, name):<28}{d['diff']:+.3f}  [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                     f"  P(diff <= 0) = {d['p_le_0']:.3f}")

    head = f"{'Monitor':<13}{'k':>8}{'premature':>11}{'miss':>8}{'timely':>8}{'extra mean':>12}{'extra median':>14}"
    lines += ["", "Stopping replay (threshold and k chosen on val; rates over trials, mean over seeds)",
              head, "-" * len(head)]
    for row in results["rows"].values():
        s = row["stopping_mean"]
        ks = ",".join(str(x["k"]) for x in row["seeds"]) if "k" in row["seeds"][0] else "-"
        fmt = lambda v: "-" if v is None else f"{v:.1f}"
        lines.append(f"{row['label']:<13}{ks:>8}{s['premature_rate']:>11.3f}{s['miss_rate']:>8.3f}"
                     f"{s['timely_rate']:>8.3f}{fmt(s['extra_steps_mean']):>12}{fmt(s['extra_steps_median']):>14}")
    return "\n".join(lines)
