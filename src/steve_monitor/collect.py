"""Record STEVE-1 trials with MineStudio. Runs inside WSL (docs/PLAN.md D1, D5, D7, D9).

One trial = one world seed x one task, T steps; frame t is what the agent sees before choosing
action a_t. Each trial directory is written to a temporary name and renamed when complete:
  frames.mp4   640x360 POV with HUD, unmasked (masking happens at feature time)
  steps.npz    actions float32[T, A] (executed env action a_t, columns ACTION_COLUMNS),
               gui_open bool[T], player_pos float32[T, 5] (x, y, z, pitch, yaw),
               inv_counts int16[T, K] (quantity of each item in meta["inv_items"] at frame t)
  meta.json    seed, task, split, prompt, cond_scale, T, inv_items, timing, versions
Labels are derived afterwards (scripts/make_labels.py), so the label definition can change
without recollecting.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from steve_monitor.synthetic import ACTION_COLUMNS

STEVE_WEIGHTS = "CraftJarvis/MineStudio_STEVE-1.official"
RENDER_W, RENDER_H, FPS = 640, 360, 20
EMPTY_ITEMS = {"none", "air"}
TASK_INDEX = {"logs": 0, "dirt": 1}


class SpawnBiome:
    """Per-trial spawn biome. MineStudio's PreferredSpawnBiome handler calls this whenever it writes a
    reset's mission XML, so one simulator can serve trials with different biomes (None = world spawn)."""

    def __init__(self):
        self.value: str | None = None

    def __call__(self) -> str | None:
        return self.value


def make_sim():
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import MaskActionsCallback

    # D1: with /dev/dxg present, WSL2's Mesa silently renders through D3D12 on the Ryzen iGPU. All
    # instances then share its memory and fail together (GL_OUT_OF_MEMORY in glReadPixels), and even
    # D3D12 on the RTX 4090 manages only ~18 steps/s because of the frame readback through Windows.
    # CPU rendering (llvmpipe) ran at 50-55 steps/s per instance. The Java child process inherits this.
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    # D5: the E-key inventory screen shows every item count, so the key is masked for the whole run.
    # STEVE-1 was trained on 128x128 inputs; info["pov"] keeps the full 640x360 render for recording.
    spawn = SpawnBiome()
    sim = MinecraftSim(obs_size=(128, 128), preferred_spawn_biome=spawn,
                       callbacks=[MaskActionsCallback(inventory=0)])
    sim.spawn_biome = spawn
    return sim


def load_policy(device: str):
    from minestudio.models import SteveOnePolicy

    return SteveOnePolicy.from_pretrained(STEVE_WEIGHTS).to(device).eval()


def inventory_counts(inventory: dict) -> dict[str, int]:
    """Total quantity per item type over all inventory slots."""
    counts: dict[str, int] = {}
    for slot in inventory.values():
        item = str(slot.get("type", "none"))
        if item not in EMPTY_ITEMS:
            counts[item] = counts.get(item, 0) + int(slot.get("quantity", 0))
    return counts


def action_row(env_action: dict) -> np.ndarray:
    """The executed env action as one row in ACTION_COLUMNS order; camera in degrees."""
    pitch, yaw = np.asarray(env_action["camera"], dtype=np.float32).reshape(-1)[:2]
    camera = {"camera_pitch": pitch, "camera_yaw": yaw}
    return np.array(
        [camera[c] if c in camera else np.asarray(env_action.get(c, 0)).item() for c in ACTION_COLUMNS],
        dtype=np.float32,
    )


def player_pose(info: dict) -> list[float]:
    """(x, y, z, pitch, yaw) from MineStudio's info, NaN where a field is missing."""
    pos = info.get("player_pos") or info.get("location_stats") or {}
    names = (("x", "xpos"), ("y", "ypos"), ("z", "zpos"), ("pitch",), ("yaw",))
    return [float(np.asarray(next((pos[n] for n in alts if n in pos), np.nan)).reshape(-1)[0]) for alts in names]


class VideoWriter:
    """Streams RGB frames to an H.264 mp4 so a 1,200-step trial never sits in RAM."""

    def __init__(self, path: Path):
        import av

        self._av = av
        self.container = av.open(str(path), mode="w", format="mp4")
        self.stream = self.container.add_stream("h264", rate=FPS)
        self.stream.width, self.stream.height, self.stream.pix_fmt = RENDER_W, RENDER_H, "yuv420p"

    def write(self, rgb: np.ndarray) -> None:
        frame = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def run_trial(sim, policy, *, task: str, seed: int, split: str, prompt: str, cond_scale: float,
              n_steps: int, out_dir: Path, spawn_biome: str | None = None, init_commands: list[str] | None = None,
              extra_meta: dict | None = None) -> dict:
    import torch

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.manual_seed(seed * len(TASK_INDEX) + TASK_INDEX[task])  # reproducible goal sample and actions
    device = next(policy.parameters()).device

    t0 = time.time()
    sim.spawn_biome.value = spawn_biome
    sim.env.seed(seed)  # D7: MineStudio applies a seed to the next reset only, then forgets it
    obs, info = sim.reset()
    # D15: per-trial setup commands, e.g. "/give @s minecraft:wooden_axe". Same mechanism as MineStudio's
    # CommandsCallback (one chat step per command, then re-wrap), but per trial, because one simulator
    # serves both tasks. These steps happen before step 0 and are not recorded.
    for command in init_commands or []:
        cmd_obs, _, _, cmd_info = sim.env.execute_cmd(command)
        obs.update(cmd_obs)
        info.update(cmd_info)
    if init_commands:
        obs, info = sim._wrap_obs_info(obs, info)
    reset_seconds = time.time() - t0

    with torch.inference_mode():
        # D9: one goal embedding per trial. Without precomputed mineclip_embeds, forward() would
        # re-sample the text prior at every step.
        condition = policy.prepare_condition({"cond_scale": cond_scale, "text": prompt})

    video = VideoWriter(tmp / "frames.mp4")
    actions = np.zeros((n_steps, len(ACTION_COLUMNS)), np.float32)
    gui_open = np.zeros(n_steps, bool)
    pose = np.full((n_steps, 5), np.nan, np.float32)
    inventory_rows: list[dict[str, int]] = []
    state = None
    t1 = time.time()
    for t in range(n_steps):
        video.write(info["pov"])
        inventory_rows.append(inventory_counts(info["inventory"]))
        gui_open[t] = bool(info.get("is_gui_open", False))
        pose[t] = player_pose(info)

        image = torch.from_numpy(obs["image"]).to(device)[None, None]  # [B=1, T=1, 128, 128, 3]
        with torch.inference_mode():
            # "BT*" with our own batch dims: the "*" path re-batchifies the nested condition and
            # would turn the [1, 512] goal embedding into [1, 1, 1, 512].
            agent_action, state = policy.get_action({"image": image, "condition": condition}, state, input_shape="BT*")
        action = {"buttons": agent_action["buttons"][0, 0], "camera": agent_action["camera"][0, 0]}
        obs, _, _, _, info = sim.step(action)  # step() rewrites `action` into the executed env action
        actions[t] = action_row(action)
    video.close()
    step_seconds = time.time() - t1

    items = sorted({item for row in inventory_rows for item in row})
    inv_counts = np.array([[row.get(item, 0) for item in items] for row in inventory_rows], np.int16)
    np.savez_compressed(tmp / "steps.npz", actions=actions, gui_open=gui_open, player_pos=pose,
                        inv_counts=inv_counts.reshape(n_steps, len(items)))
    meta = {
        "seed": seed, "task": task, "split": split, "prompt": prompt, "cond_scale": cond_scale,
        "spawn_biome": spawn_biome, "init_commands": list(init_commands or []),
        "T": n_steps, "inv_items": items, "action_columns": list(ACTION_COLUMNS),
        "gui_open_frames": int(gui_open.sum()),
        "reset_seconds": round(reset_seconds, 1), "step_seconds": round(step_seconds, 1),
        "steps_per_second": round(n_steps / step_seconds, 2),
        **(extra_meta or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    return meta


def worker_loop(worker_id: int, device: str, jobs, results, out_root: str, n_steps: int,
                extra_meta: dict, lp_threads: int) -> None:
    """One simulator + one policy; pulls jobs until it receives None. Recreates the sim after a crash."""
    os.environ["LP_NUM_THREADS"] = str(lp_threads)  # cap Mesa's software renderer per instance
    policy = load_policy(device)
    sim = make_sim()
    while (job := jobs.get()) is not None:
        out_dir = Path(out_root) / job["task"] / str(job["seed"])
        try:
            meta = run_trial(sim, policy, out_dir=out_dir, n_steps=n_steps,
                             extra_meta={**extra_meta, "worker": worker_id}, **job)
            results.put(("ok", job, meta["steps_per_second"], meta["reset_seconds"]))
        except Exception:
            results.put(("error", job, traceback.format_exc(limit=3), None))
            try:
                sim.close()
            except Exception:
                pass
            sim = make_sim()
    sim.close()
