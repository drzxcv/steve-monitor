# steve-monitor

Recognizing task completion in Minecraft. We compare gradient-boosted trees with a small temporal CNN at deciding when a STEVE-1 agent has collected enough logs (at least 4) or dirt (at least 4). The monitors see only masked gameplay frames and recent actions.

Deautaun Ross and Chase Calodney · Track 4: Applied Deep Learning Investigation

- Proposal: [docs/project_proposal.pdf](docs/project_proposal.pdf)
- Plan, decisions and data format: [docs/PLAN.md](docs/PLAN.md)

This branch (`forest-mineclip`) holds the full study: one pipeline evaluated in two scenarios recorded on the same 250 worlds (PLAN.md D15). In the **equipped** scenario the agent starts at world spawn with a wooden axe or shovel. In the **forest** scenario it starts in a forest, empty-handed.

**Results:** see [results/RESULTS.md](results/RESULTS.md); the paper is [paper/main.pdf](paper/main.pdf).
- The learned monitors beat the time-only rule in both scenarios.
- The CNN never beats XGBoost.
- With a 24-second input window, history adds about 0.09 macro-F1 in the forest scenario and nothing in the equipped one. The pre-registered paired interaction excludes 0.

## Setup (Windows host + WSL2)

MineStudio's simulator runs only on Linux, so everything simulator-related runs in WSL2 Ubuntu 22.04.

1. In an administrator PowerShell, run `wsl --install --no-distribution` and reboot. Windows 10's built-in `wsl.exe` doesn't know versioned names like `Ubuntu-22.04` until WSL is updated.
2. Run `wsl --install -d Ubuntu-22.04` and create your Linux user.
3. In Ubuntu, install the system packages: one `sudo apt` line at the top of [scripts/setup_wsl.sh](scripts/setup_wsl.sh).
4. In Ubuntu, from the repo folder (`/mnt/c/.../steve-monitor`), run `bash scripts/setup_wsl.sh`. It is safe to rerun, and its first phase doesn't need the apt packages.

Collecting gameplay (inside WSL, with the venv active):

```
python scripts/smoke_test.py                                   # seed check + one short STEVE-1 trial
python scripts/collect.py --split pilot --workers 8            # restartable; skips finished trials
python scripts/collect.py --split train val test --workers 8   # 500 study trials, ~1.5 h; rerun to fill reset timeouts
python scripts/make_labels.py                                  # labels from the recorded inventories
python scripts/leakage_probe.py --split pilot                  # which screen regions predict the label (PLAN D4)
python scripts/extract_features.py                             # MineCLIP features, HUD band and toasts masked
python scripts/extract_features.py --mask hud,toasts,hand --name mineclip_hand   # also masks the held item
```

The commands above record the forest scenario into `data/`. The equipped scenario uses its own task file and data folder:

```
python scripts/collect.py --split pilot train val test --workers 8 --out data/equipped/trials --tasks-config configs/tasks_equipped.yaml
python scripts/make_labels.py --root data/equipped/trials --tasks-config configs/tasks_equipped.yaml
python scripts/extract_features.py --root data/equipped/trials --features data/equipped/features --mask hud,toasts,hand --name mineclip_hand
```

Training and evaluation take `--config`: `monitors_matched.yaml` (forest, 24 s), `monitors.yaml` (forest, 1.6 s), `monitors_equipped_long.yaml` and `monitors_equipped_short.yaml`. Then, after test:

```
python scripts/export_predictions.py --split test --config <config>   # per run, for figures and the comparison
python scripts/compare_scenarios.py                                    # paired cross-scenario bootstrap
python scripts/make_paper_figures.py                                   # paper/figures
```

## Layout

```
configs/            task protocol (tasks.yaml), monitor settings, the frozen world-seed split (splits.json)
src/steve_monitor/  package: labels, splits, data windows, monitors (models/), baselines, metrics, bootstrap, stopping replay
scripts/            entry points: setup, collection, labels, leakage probe, features, training, evaluation, figures
tests/              pytest suite (run `pytest` from the repo root)
results/            tracked result tables and figures; RESULTS.md summarizes them
paper/              LaTeX report (main.tex, refs.bib, figures/); see paper/README.md
presentation/       slide deck; build_slides_7_13.py rebuilds slides 7–13 into v14, slides 1–6 are copied unchanged
docs/               proposal and plan
data/, runs/        recordings, features and model runs (gitignored)
```

The recordings in `data/` (3.4 GB of trials, 1.3 GB of features) are kept by the authors outside git. STEVE-1 samples its actions, so recollecting from the same seeds gives different trials.

## Modeling pipeline

Settings live in [configs/monitors.yaml](configs/monitors.yaml): history lengths (latest = 1, history = 32, the same for both models), at most 6 configs per model, 3 training seeds, the stopping-k grid and the bootstrap. Any key can be overridden with `--set key=value`.

```
python scripts/train.py                 # PCA on train worlds; configs, thresholds and k chosen on val -> runs/main/
python scripts/evaluate.py --split val  # dry run on val
python scripts/evaluate.py              # test, once, after G2 (a rerun needs --force)
```

The secondary run uses the main study's input design (16 frames 32 steps apart, plus running action totals) and its model sizes. It works the same way with `--config configs/monitors_matched.yaml` and writes to `runs/matched/`.

`evaluate.py` prints the main table (time-only, XGB latest/history, CNN latest/history: macro-F1 mean ± sd over seeds, 95% world-bootstrap CI, per-task F1, Brier, ms/step), the paired CNN − XGB history difference, and the stopping replay. Everything is also written to `runs/<run_name>/results_<split>.json`.

To try it without gameplay, write synthetic trials in the same layout and point the config at them:

```
python -m steve_monitor.synthetic --root data/synthetic --n-per-split 20
python scripts/train.py --set data_root=data/synthetic encoder=synthetic run_name=synthetic
python scripts/evaluate.py --set data_root=data/synthetic encoder=synthetic run_name=synthetic
```
