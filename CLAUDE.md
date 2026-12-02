# steve-monitor: notes for Claude sessions

Course project: task-completion monitors (XGBoost vs. a small causal CNN) for STEVE-1 gameplay recorded with MineStudio. Read [docs/PLAN.md](docs/PLAN.md) first: schedule, decisions D1–D15, data contract. Record decision changes there with a date and reason. Target: Tue 2026-12-01.

## Branches and the study
- This branch, `forest-mineclip`, holds the full study: one pipeline in two scenarios on the same 250 worlds (PLAN.md D15).
  - forest: `data/`, runs `matched` (24 s window) and `main` (1.6 s window);
  - equipped: `data/equipped/`, runs `equipped_long` and `equipped_short`.
- Chase's separate earlier pipeline lives on `main` and `masked-inputs-pilot` (package `mcmon`). The paper doesn't use it. The histories are unrelated: never merge or force-push across them without the team's decision.
- `results/RESULTS.md` summarizes the results. `paper/` holds the LaTeX report, whose figures come from `scripts/make_paper_figures.py`. Build in `paper/` with `pdflatex main; bibtex main; pdflatex main; pdflatex main`, adding `--disable-installer` on MiKTeX so a missing package fails instead of downloading.
- `presentation/` holds the course deck. Chase owns slides 1–6: never change them. Slides 7–13 come from `presentation/build_slides_7_13.py`, which copies `Forest_Research_Revised_v13.pptx` to `..._v14.pptx` and replaces only those slides and slide 11's chart (`make_slide_figures.py`). A rebuild overwrites v14, so change the script, not the .pptx. Talking points: `presentation/speaker_notes_slides_7-13.md`.

## Rules that protect the results
- Monitor inputs are masked-frame features, past actions, task id and elapsed time only. Never inventory counts, unmasked HUD pixels or future steps.
- `configs/splits.json` is frozen: never regenerate or edit it. Pilot seeds are disjoint from the study worlds.
- Configs and thresholds are chosen on val. Test metrics are computed once, after G2. G2 and the single test evaluation are done for all four runs (forest: `e2e1b62`; equipped: `bffdfad`): don't rerun `evaluate.py` on test. Anything new is exploratory and runs on val.
- Both monitors get identical features, history length and samples. The time-only baseline stays in the main results table.

## Environment
- Simulator code runs in WSL2 Ubuntu 22.04, because MineStudio refuses native Windows. From Windows, run commands in the venv (`~/.venvs/steve-monitor`) with `wsl.exe -d Ubuntu-22.04 --exec bash scripts/wsl_run.sh <command...>` from the repo root. WSL starts in the same folder under `/mnt/c`. From Git Bash, prefix `MSYS_NO_PATHCONV=1` whenever an argument is an absolute `/path`. Avoid `wsl -- bash -lc '...'`: wsl.exe hands that string to a second shell, which expands `$variables` before your script sees them.
- Git and `gh` run on the Windows side. Keep LF line endings (`.gitattributes`).
- `data/`, `runs/` and `outputs/` are gitignored. So is `docs/professor_feedback_post_proposal.txt`, on purpose: the repo is public and the file contains a grade. The recordings in `data/` (3.4 GB of trials, 1.3 GB of features) are kept locally as evidence. Don't delete them.
- Hardware: 2× RTX 4090 (24 GB each), Ryzen 9 7950X (32 threads), 191 GB RAM.
