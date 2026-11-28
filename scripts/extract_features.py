"""MineCLIP per-frame features of masked frames (PLAN.md D3, D4) -> data/features/{name}/{task}/{seed}.npy

  python scripts/extract_features.py                                            # hud,toasts -> data/features/mineclip/
  python scripts/extract_features.py --mask hud,toasts,hand --name mineclip_hand  # if the probe flags the hand box
Toasts are masked by observation (D4); the hand box waits for the leakage probe's AUROC >= 0.60 rule.
Existing feature files are skipped; delete the folder to re-extract with a different mask.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.collect import load_policy  # noqa: E402
from steve_monitor.hud_mask import BOXES, apply_mask  # noqa: E402
from steve_monitor.video import read_frames  # noqa: E402


@torch.inference_mode()
def encode(mineclip, frames: np.ndarray, device: str, batch: int = 256) -> np.ndarray:
    """[T, 360, 640, 3] uint8 -> [T, 512] float16, resized to MineCLIP's 160x256 the way STEVE-1 does."""
    chunks = []
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(frames[i:i + batch]).to(device).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(160, 256), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            chunks.append(mineclip.forward_image_features(x).float().cpu())
    return torch.cat(chunks).numpy().astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/trials")
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--mask", default="hud,toasts", help=f"comma-separated boxes from {sorted(BOXES)}, or none")
    ap.add_argument("--name", default="mineclip")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    box_names = [] if args.mask == "none" else args.mask.split(",")
    boxes = [BOXES[name] for name in box_names]
    out_root = ROOT / args.features / args.name
    out_root.mkdir(parents=True, exist_ok=True)
    mask_file, mask_info = out_root / "mask.json", {"boxes": box_names, "gui_frames_blanked": True}
    if mask_file.exists() and json.loads(mask_file.read_text()) != mask_info:
        raise SystemExit(f"{out_root} holds features made with another mask ({mask_file.read_text().strip()}); "
                         "pick a different --name")
    mask_file.write_text(json.dumps(mask_info) + "\n")

    mineclip = load_policy(args.device).mineclip
    trials = [d for d in sorted((ROOT / args.root).glob("*/*")) if (d / "meta.json").exists()]
    for i, tdir in enumerate(trials, 1):
        out = out_root / tdir.parent.name / f"{tdir.name}.npy"
        if out.exists():
            continue
        frames = read_frames(tdir / "frames.mp4")
        with np.load(tdir / "steps.npz") as steps:
            gui_open = steps["gui_open"]
        if len(frames) != len(gui_open):
            raise RuntimeError(f"{tdir}: {len(frames)} video frames but {len(gui_open)} steps")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, encode(mineclip, apply_mask(frames, boxes, gui_open), args.device))
        print(f"[{i}/{len(trials)}] {tdir.parent.name}/{tdir.name}", flush=True)


if __name__ == "__main__":
    main()
