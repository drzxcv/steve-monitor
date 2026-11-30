"""Collect STEVE-1 trials in parallel. Run inside WSL, e.g. through scripts/wsl_run.sh:

  python scripts/collect.py --split pilot --workers 4
  python scripts/collect.py --split train val test --workers 10

Finished trials are skipped, so an interrupted run can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.collect import STEVE_WEIGHTS, worker_loop  # noqa: E402
from steve_monitor.splits import load_splits  # noqa: E402


def provenance() -> dict:
    from importlib.metadata import version

    from huggingface_hub import snapshot_download

    weights = snapshot_download(STEVE_WEIGHTS, local_files_only=True)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"minestudio": version("minestudio"), "weights_revision": Path(weights).name, "git_commit": commit}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", required=True, help="pilot, train, val and/or test")
    ap.add_argument("--tasks", nargs="+", default=None, help="default: every task in configs/tasks.yaml")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--limit", type=int, default=None, help="only the first N seeds of each split")
    ap.add_argument("--steps", type=int, default=None, help="override episode_max_steps (smoke tests)")
    ap.add_argument("--out", default="data/trials")
    ap.add_argument("--tasks-config", default="configs/tasks.yaml",
                    help="task protocol; configs/tasks_equipped.yaml for the equipped scenario (PLAN.md D15)")
    ap.add_argument("--lp-threads", type=int, default=4, help="Mesa software-renderer threads per simulator")
    ap.add_argument("--spawn-biome", default=None, help="pilot variants: override tasks.yaml (use 'none' for world spawn)")
    ap.add_argument("--cond-scale", type=float, default=None, help="pilot variants: override tasks.yaml")
    ap.add_argument("--prompt", default=None, help="pilot variants: override tasks.yaml (use with one --tasks entry)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.tasks_config).read_text(encoding="utf-8"))
    splits = load_splits(ROOT / "configs" / "splits.json")
    tasks = args.tasks or list(cfg["tasks"])
    n_steps = args.steps or cfg["episode_max_steps"]
    out_root = (ROOT / args.out).resolve()

    def settings(task: str) -> dict:
        t = cfg["tasks"][task]
        biome = args.spawn_biome if args.spawn_biome is not None else t.get("spawn_biome")
        return {"prompt": args.prompt or t["prompt"],
                "cond_scale": args.cond_scale if args.cond_scale is not None else float(t.get("cond_scale", 4.0)),
                "spawn_biome": None if biome in (None, "none") else biome,
                "init_commands": list(t.get("init_commands", []))}

    jobs = [
        {"task": task, "seed": seed, "split": split, **settings(task)}
        for task in tasks for split in args.split for seed in splits[split][: args.limit]
        if not (out_root / task / str(seed) / "meta.json").exists()
    ]
    n_workers = min(args.workers, len(jobs))
    print(f"{len(jobs)} trials to collect ({n_steps} steps each) with {n_workers} workers", flush=True)
    if not jobs:
        return

    ctx = mp.get_context("spawn")
    job_q, result_q = ctx.Queue(), ctx.Queue()
    for job in jobs + [None] * n_workers:
        job_q.put(job)
    extra = provenance()
    procs = [
        ctx.Process(target=worker_loop, args=(i, f"cuda:{args.gpus[i % len(args.gpus)]}", job_q, result_q,
                                              str(out_root), n_steps, extra, args.lp_threads))
        for i in range(n_workers)
    ]
    for p in procs:
        p.start()

    t0, received, failures = time.time(), 0, 0
    while received < len(jobs):
        try:
            status, job, detail, reset_s = result_q.get(timeout=120)
        except queue.Empty:
            if not any(p.is_alive() for p in procs):
                print("all workers exited early", flush=True)
                break
            continue
        received += 1
        minutes = (time.time() - t0) / 60
        eta = minutes / received * (len(jobs) - received)
        if status == "ok":
            print(f"[{received}/{len(jobs)}] {job['task']:4s} {job['seed']:>10}  {detail:5.1f} steps/s  "
                  f"reset {reset_s:4.0f}s  | {minutes:5.1f} min, ~{eta:.0f} min left", flush=True)
        else:
            failures += 1
            print(f"[{received}/{len(jobs)}] {job['task']} {job['seed']} FAILED\n{detail}", flush=True)
            with open(out_root / "failures.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({**job, "error": detail}) + "\n")
    for p in procs:
        p.join()
    print(f"done: {received - failures} ok, {failures} failed, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
