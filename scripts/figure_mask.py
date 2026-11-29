"""Figure: one recorded frame, unmasked with the masked regions outlined, and as the monitors see it.

  python scripts/figure_mask.py [--task logs --seed 2114886746 --after 40]   # -> results/figures/mask.png

The frame is taken `--after` steps after the trial's first completion, so the held item, hotbar
counts and a toast are usually visible. Pilot worlds only, so no study trial is shown.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.hud_mask import BOXES, apply_mask  # noqa: E402
from steve_monitor.video import read_frames  # noqa: E402

MASKED = ("hud", "toasts", "hand")                   # the monitors' mask (PLAN.md D4)
COLORS = {"hud": (230, 80, 60), "toasts": (60, 140, 230), "hand": (240, 180, 40)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="logs")
    ap.add_argument("--seed", type=int, default=2114886746)
    ap.add_argument("--after", type=int, default=40)
    ap.add_argument("--out", default="results/figures/mask.png")
    args = ap.parse_args()

    tdir = ROOT / "data" / "trials" / args.task / str(args.seed)
    meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
    if meta["split"] != "pilot":
        sys.exit("use a pilot world for figures")
    t = min((meta["first_completion_step"] or 600) + args.after, meta["T"] - 1)
    frame = read_frames(tdir / "frames.mp4")[t]
    outlined = frame.copy()
    for name in MASKED:
        x0, y0, x1, y1 = BOXES[name]
        cv2.rectangle(outlined, (x0, y0), (x1 - 1, y1 - 1), COLORS[name], 2)
        cv2.putText(outlined, name, (x0 + 4, y0 + 14 if y0 < 20 else y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLORS[name], 1, cv2.LINE_AA)
    masked = apply_mask(frame[None], [BOXES[n] for n in MASKED])[0]
    gap = np.full((frame.shape[0], 8, 3), 255, np.uint8)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate([outlined, gap, masked], axis=1), cv2.COLOR_RGB2BGR))
    print(f"{args.task}/{args.seed} step {t} -> {out}")


if __name__ == "__main__":
    main()
