"""Contact sheet of frames around a trial's first item pickup, with the mask boxes outlined.

Used to calibrate the hand and toast boxes (PLAN.md D4) on real frames. Reads the raw inventory
counts, so it doesn't depend on the label definition.

  python scripts/inspect_frames.py data/trials/logs/1234567 --out runs/pilot/sheet_logs_1234567.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.hud_mask import BOXES  # noqa: E402
from steve_monitor.video import read_frames  # noqa: E402

COLORS = {"hud": (255, 0, 0), "hotbar": (255, 255, 0), "hand": (0, 255, 0), "toasts": (0, 128, 255)}
OFFSETS = (-10, 0, 2, 10, 30, 60, 100, 140)  # steps relative to the first pickup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trial", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = json.loads((args.trial / "meta.json").read_text(encoding="utf-8"))
    with np.load(args.trial / "steps.npz") as steps:
        total = steps["inv_counts"].sum(axis=1) if steps["inv_counts"].size else np.zeros(meta["T"])
    gained = np.flatnonzero(np.diff(total) > 0)
    first = int(gained[0]) + 1 if gained.size else 0
    frames = read_frames(args.trial / "frames.mp4")
    picks = [t for t in (first + o for o in OFFSETS) if 0 <= t < len(frames)]

    tiles = []
    for t in picks:
        tile = np.ascontiguousarray(frames[t])
        for name, (x0, y0, x1, y1) in BOXES.items():
            cv2.rectangle(tile, (x0, y0), (x1 - 1, y1 - 1), COLORS[name], 1)
        cv2.putText(tile, f"t={t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"first pickup at t={first if gained.size else 'never'}; frames {picks} -> {args.out}")


if __name__ == "__main__":
    main()
