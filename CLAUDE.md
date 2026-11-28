# steve-monitor: notes for Claude sessions

Course project: task-completion monitors (XGBoost vs. a small causal CNN) for STEVE-1 gameplay recorded with MineStudio. Read [docs/PLAN.md](docs/PLAN.md) first: schedule, decisions D1–D10, data contract. Record decision changes there with a date and reason. Target: Fri 2026-11-27.

## Rules that protect the results
- Monitor inputs are masked-frame features, past actions, task id and elapsed time only. Never inventory counts, unmasked HUD pixels or future steps.
- `configs/splits.json` is frozen: never regenerate or edit it. Pilot seeds are disjoint from the study worlds.
- Configs and thresholds are chosen on val. Test metrics are computed once, after G2.
- Both monitors get identical features, history length and samples. The time-only baseline stays in the main results table.

## Environment
- Simulator code runs in WSL2 Ubuntu 22.04, because MineStudio refuses native Windows. From Windows, run commands in the venv (`~/.venvs/steve-monitor`) with `wsl.exe -d Ubuntu-22.04 --exec bash scripts/wsl_run.sh <command...>` from the repo root. WSL starts in the same folder under `/mnt/c`. From Git Bash, prefix `MSYS_NO_PATHCONV=1` whenever an argument is an absolute `/path`. Avoid `wsl -- bash -lc '...'`: wsl.exe hands that string to a second shell, which expands `$variables` before your script sees them.
- Git and `gh` run on the Windows side. Keep LF line endings (`.gitattributes`).
- `data/`, `runs/` and `outputs/` are gitignored. So is `docs/professor_feedback_post_proposal.txt`, on purpose: the repo is public and the file contains a grade.
- Hardware: 2× RTX 4090 (24 GB each), Ryzen 9 7950X (32 threads), 191 GB RAM.
