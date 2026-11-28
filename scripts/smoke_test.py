"""Smoke test inside WSL: seed reuse (PLAN.md D7) and one short STEVE-1 trial.

  python scripts/smoke_test.py      # first pilot world, task "logs", 200 steps -> data/smoke/
"""
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.collect import load_policy, make_sim, player_pose, run_trial  # noqa: E402
from steve_monitor.splits import load_splits  # noqa: E402

seed = load_splits(ROOT / "configs" / "splits.json")["pilot"][0]
cfg = yaml.safe_load((ROOT / "configs" / "tasks.yaml").read_text(encoding="utf-8"))
sim = make_sim()

poses = []
for attempt in (1, 2):
    t0 = time.time()
    sim.env.seed(seed)
    obs, info = sim.reset()
    poses.append(player_pose(info))
    print(f"reset {attempt} (seed {seed}): {time.time() - t0:.0f}s, pose {np.round(poses[-1], 1).tolist()}", flush=True)
print("pov", info["pov"].shape, info["pov"].dtype, "| obs image", obs["image"].shape)
print("info keys:", sorted(info))
print("inventory slots:", len(info["inventory"]), "| sample:", list(info["inventory"].items())[:2])
gap = float(np.linalg.norm(np.subtract(poses[0][:3], poses[1][:3])))
print(f"same seed twice -> spawn {gap:.1f} blocks apart (a few blocks = same world; hundreds = seed ignored)")

policy = load_policy("cuda:0")
meta = run_trial(sim, policy, task="logs", seed=seed, split="pilot", prompt=cfg["tasks"]["logs"]["prompt"],
                 cond_scale=4.0, n_steps=200, out_dir=ROOT / "data" / "smoke" / "logs" / str(seed))
print({k: meta[k] for k in ("steps_per_second", "reset_seconds", "inv_items", "gui_open_frames")})
sim.close()
