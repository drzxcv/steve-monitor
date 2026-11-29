"""Side-by-side results: the main study (Chase, `masked-inputs-pilot`) and this replication (PLAN.md D13).

  python scripts/compare_studies.py                  # test split -> results/replication_test.md
  python scripts/compare_studies.py --split val      # val (the main study's val numbers have no CIs)

The main study's tables are read from git (`results/test_results.csv`, `results/test_comparisons.csv`
on --main-ref) without checking that branch out. Ours come from runs/{main,matched}/results_{split}.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = [  # (label, our row key, main-study group)
    ("Time rule", "time", "time"),
    ("XGBoost, latest frame", "xgb_latest", "xgb_h1"),
    ("XGBoost, history", "xgb_history", "xgb_h16"),
    ("CNN, latest frame", "tcn_latest", "cnn_h1"),
    ("CNN, history", "tcn_history", "cnn_h16"),
]
DIFFS = [  # (label, our paired key, main-study comparison, sign that turns theirs into ours)
    ("CNN - XGBoost (history)", "cnn_minus_xgb_history", "xgb_h16 - cnn_h16", -1),
    ("XGBoost: history - latest", "xgb_history_minus_latest", "xgb_h16 - xgb_h1", 1),
    ("CNN: history - latest", "cnn_history_minus_latest", "cnn_h16 - cnn_h1", 1),
    ("XGBoost history - time rule", "xgb_history_minus_time", "xgb_h16 - time", 1),
    ("CNN history - time rule", "cnn_history_minus_time", "cnn_h16 - time", 1),
]
RUNS = [("main", "Replication, our design"), ("matched", "Replication, main study's design")]


def git_csv(ref: str, path: str) -> list[dict]:
    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{path}"],
                          capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(io.StringIO(text)))


def main_study(ref: str, split: str) -> tuple[dict, dict]:
    """Per-group macro-F1 (mean over seeds, CI on test) and per-task F1; paired differences on test."""
    runs = git_csv(ref, "results/test_results.csv")
    col = "test_macro_f1" if split == "test" else "val_macro_f1"
    groups: dict[str, dict] = {}
    for r in runs:
        g = groups.setdefault(r["group"], {"macro": [], "logs": [], "dirt": []})
        g["macro"].append(float(r[col]))
        if split == "test":
            g["logs"].append(float(r["logs_f1"]))
            g["dirt"].append(float(r["dirt_f1"]))
    rows = {k: {"mean": sum(v["macro"]) / len(v["macro"]), "ci": None,
                "f1": {t: (sum(v[t]) / len(v[t]) if v[t] else None) for t in ("logs", "dirt")}}
            for k, v in groups.items()}
    diffs = {}
    if split == "test":
        for r in git_csv(ref, "results/test_comparisons.csv"):
            est, lo, hi = float(r["estimate"]), float(r["lo"]), float(r["hi"])
            if r["quantity"] in rows:
                rows[r["quantity"]]["ci"] = (lo, hi)
            else:
                diffs[r["quantity"]] = (est, lo, hi)
    return rows, diffs


def fmt(mean, ci=None) -> str:
    if mean is None:
        return "—"
    return f"{mean:.3f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")


def fmt_diff(d) -> str:
    if d is None:
        return "—"
    est, lo, hi = d
    mark = " *" if lo > 0 or hi < 0 else ""
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]{mark}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--main-ref", default="origin/masked-inputs-pilot")
    ap.add_argument("--out", default=None, help="default: results/replication_{split}.md")
    args = ap.parse_args()

    theirs, their_diffs = main_study(args.main_ref, args.split)
    ours = {}
    for run, _ in RUNS:
        path = ROOT / "runs" / run / f"results_{args.split}.json"
        ours[run] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    head = ["Monitor", "Main study (Chase)"] + [label for _, label in RUNS]
    lines = [f"# Main study vs replication ({args.split})", "",
             "Macro-F1 (mean over 3 training seeds) with the 95% world-bootstrap interval; "
             "per-task F1 below. Each study evaluates its own worlds, so compare conclusions, not decimals.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, key, group in ROWS:
        cells = [label, fmt(theirs.get(group, {}).get("mean"), theirs.get(group, {}).get("ci"))]
        for run, _ in RUNS:
            row = ours[run]["rows"].get(key) if ours[run] else None
            cells.append(fmt(row["macro_f1_mean"], row["macro_f1_ci"]) if row else "—")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "Per-task F1 (logs / dirt):", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, key, group in ROWS:
        f1 = theirs.get(group, {}).get("f1", {})
        cells = [label, f"{f1['logs']:.2f} / {f1['dirt']:.2f}" if f1.get("logs") is not None else "—"]
        for run, _ in RUNS:
            row = ours[run]["rows"].get(key) if ours[run] else None
            cells.append(f"{row['f1_mean']['logs']:.2f} / {row['f1_mean']['dirt']:.2f}" if row else "—")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "Paired macro-F1 differences, same resampled worlds for both sides (* = interval excludes 0):", "",
              "| Difference | Main study (Chase) | " + " | ".join(label for _, label in RUNS) + " |",
              "|" + "---|" * (2 + len(RUNS))]
    for label, key, their_key, sign in DIFFS:
        d = their_diffs.get(their_key)
        their = None if d is None else (sign * d[0], *sorted(sign * x for x in d[1:]))   # flip sign, keep lo < hi
        cells = [label, fmt_diff(their)]
        for run, _ in RUNS:
            p = (ours[run] or {}).get("paired", {}).get(key)
            cells.append(fmt_diff((p["diff"], *p["ci"])) if p else "—")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## How the studies differ", "",
              "| | Main study | Replication, our design | Replication, main study's design |",
              "|---|---|---|---|",
              "| Worlds | its own 250 | 250 others (no shared seed) | same as our design |",
              "| Spawn, agent | random spawn; guidance 6; `/give` axe or shovel | forest spawn; guidance 7; empty hands | same |",
              "| Labels | count ≥ 4 at each step | stay 1 after the first time count ≥ 4 | same |",
              "| Mask | hotbar band + pop-ups | HUD band + toasts + held item (leakage probe) | same |",
              "| Encoder | ResNet-18 | MineCLIP image tower, PCA to 64 | same |",
              "| History | 16 frames, 32 steps apart, + running action totals | 32 consecutive frames | 16 frames, 32 apart, + running totals |",
              "| Configs | 6 per model, chosen on val | ≤ 6 per model, chosen on val | fixed: XGBoost depth 4, CNN 128 channels |"]
    out = Path(args.out) if args.out else ROOT / "results" / f"replication_{args.split}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")           # Windows consoles default to cp1252
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
