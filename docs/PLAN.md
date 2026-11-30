# Plan and decision log

Working target: **Tue 2026-12-01**, using the extension; the original target was Fri 11/27. Proposal: [project_proposal.pdf](project_proposal.pdf). The advisor's feedback (2026-11-13) is folded in below; the original stays local (gitignored, it contains a grade).

## Non-negotiables

- **Monitor inputs:** features of *masked* frames, past actions, task id, elapsed time. Never inventory counts, never unmasked HUD pixels, never future steps.
- **Splits by world:** `configs/splits.json` holds 150/50/50 seeds. It was generated on 2026-11-20, before any gameplay, and is frozen. Both tasks of a world share its split; the 12 pilot seeds are separate.
- **Selection on validation only:** at most 6 configs per model, thresholds chosen on val, 3 training seeds per selected config. Test is evaluated once, after G2.
- **Identical inputs for both monitors:** same features, history length and samples.
- **Time-only baseline** in the main results table (advisor).
- **Named, justified encoder** (D3) and **HUD masked plus leakage probed in the pilot** (D4), both from the advisor.

## Schedule

Revised 2026-11-27, when WSL2 was installed.

| Day | Work | Checkpoint |
|---|---|---|
| Fri 11/27 | apt packages → simulator check → `scripts/smoke_test.py` → pilot collection | **G0**: seeded trial with video and inventory |
| Sat 11/28 | Labels + pilot checks (checklist below) → freeze protocol → full collection → features | **G1**: protocol frozen in this file |
| Sun 11/29 | Training (configs on val, 3 seeds), history vs latest, time baseline; test evaluation once | **G2**: results frozen |
| Mon 11/30 | Bootstrap, stopping replay, error analysis, figures; report and slides | |
| Tue 12/1 | Final pass, reproduction steps in README, submit | |

Already done:
- The environment: WSL2 Ubuntu 22.04, venv `~/.venvs/steve-monitor`, STEVE-1 weights.
- STEVE-1 checked on the GPU: 410M parameters, 5 ms per action, 2.2 GB VRAM.
- The modeling pipeline, tested on synthetic trials: 23/27 tests pass in WSL; the other 4 wait on `count_target_items`.
- The collector, the labeling step, the mask and the feature extractor.
- The simulator under WSL2 with Xvfb (2026-11-27): MineStudio's 100-step test ran at about 18 steps/s per instance; a hard reset takes about 24 s.
- The full collection (2026-11-27): all 500 study trials, under the frozen protocol (D11, D12).
- MineCLIP features of all 524 trials (2026-11-28), in two mask variants so the leakage probe only picks a folder: `data/features/mineclip` (HUD band + toasts) and `data/features/mineclip_hand` (+ hand box). About 12 min for both on the two GPUs.

If the simulator or STEVE-1 can't be made to work, send one message to Prof. Metsis with the status and the proposed adjustment (R1). No other advisor contact is planned.

## Decisions

Append changes with a date and reason; don't rewrite earlier entries.

- **D1 Platform.** WSL2 Ubuntu 22.04 on the Windows workstation (2× RTX 4090, 32 threads, 191 GB RAM).
  - MineStudio raises "Your operating system is not supported yet" on Windows (`malmo.py`), and its launcher is a bash script that uses `xvfb-run`.
  - Rendering is on the CPU under Xvfb. That is the maintainers' default, and the GPU-render path silently falls back to CPU on master anyway.
  - *Correction 2026-11-27:* WSL2's Mesa does **not** default to the CPU. With `/dev/dxg` present it renders through D3D12 on the Ryzen **iGPU**.
    - In pilot round 2 (forest spawn), all 8 instances failed together with `GL_OUT_OF_MEMORY in glReadPixels`: 24 of 48 trials lost.
    - Single-instance benchmark: iGPU ~18–20 steps/s, D3D12 on the RTX 4090 ~18 steps/s (the frame readback through Windows dominates), **llvmpipe CPU rendering 50–55 steps/s**.
    - `make_sim()` now sets `LIBGL_ALWAYS_SOFTWARE=1`; the Java child process inherits it.
    - Round-1 pilot trials were rendered on the iGPU. They are used only for pilot decisions, and all study trials are rendered on the CPU.
- **D2 Versions.**
  - MineStudio @ `278aa85` (GitHub master, 2025-10-10).
  - STEVE-1 weights: HF `CraftJarvis/MineStudio_STEVE-1.official`; record the revision hash when downloading.
  - *2026-11-27, as installed:*
    - STEVE-1 weights revision `34e18c2fd00058deb371b6c34b183eb52de8166c`.
    - `transformers` pinned to 4.x (4.57.6). STEVE-1 tokenizes its prompt with transformers' CLIP tokenizer, and uv would otherwise pick 5.x, a newer major version than MineStudio's code.
    - opencv overridden to 4.10.0.84, because MineStudio's pin was yanked from PyPI.
    - `numpy` 1.26.
  - Engine: HF `CraftJarvis/SimulatorEngine`.
  - Torch 2.5.1 + CUDA 12.4.
  - At G1, save the full `pip freeze` to `runs/env/`.
- **D3 Encoder: MineCLIP image tower** (Fan et al., NeurIPS 2022): ViT-B/16, 160×256 input, 512-d per frame. It is frozen and taken from the STEVE-1 checkpoint (`policy.mineclip.forward_image_features`). Why this one:
  1. It is Minecraft-specific. It was trained contrastively on Minecraft YouTube video and narration, so trees, logs and dirt are in its vocabulary.
  2. STEVE-1's goals live in this embedding space, and the weights ship inside the STEVE-1 checkpoint, so there is no extra model or dependency.
  3. We use per-frame features, not MineCLIP's 16-frame video pooling. All temporal modeling stays inside the monitors, so "latest frame only" really has no history.
  - Fallback: DINOv2 ViT-S/14 (384-d). Resize full frames ourselves: its default center-crop would cut the bottom rows and most of the hand.
- **D4 Mask (monitor input only).** STEVE-1 keeps seeing normal frames, as it was trained. Boxes are `(x0,y0,x1,y1)` at 640×360; MineStudio fixes the GUI scale at 1, so 1 GUI px = 1 screen px. Masked boxes are filled with constant gray before resizing to 160×256.
  - Always masked: the HUD band `(200,299,420,360)`. It covers the hotbar `(228,337,412,360)`, the offhand slot, the XP bar, hearts and food, and the item-name tooltip `(220,299,420,312)`, which shows for about 2 s whenever the selected item changes.
  - Calibrated on pilot frames: the held item/hand, roughly `(400,96,640,360)`, and the "New Recipes Unlocked" toasts at `(480,0,640,32n)`, if they appear.
  - Pre-registered rule: add a region to the mask if a probe on that region alone reaches AUROC ≥ 0.60 on pilot data (cross-validated by world).
  - *Observed 2026-11-27 on smoke-trial frames (`runs/smoke/sheet_logs_32722623.png`):*
    - The HUD band and the hotbar box fit the real HUD exactly.
    - The resting hand sits at about x 450–560, y 260–360; tighten the hand box once a held log is visible.
    - A Minecraft **tutorial toast** ("Move with w, a, s and d") shows in the top-right box. The tutorial advances when the player obtains wood, so the toast region carries logs-task progress; expect the probe to flag it.
  - *Calibrated 2026-11-27 on pilot frames (`runs/pilot/sheet_logs_2114886746.png`, `sheet_dirt_135849271.png`):*
    - The item-name tooltip ("Oak Log", "Dirt") appears inside the HUD band.
    - "New Recipes Unlocked!" fills the top-right box right after the first log, so **the toasts box is masked**.
    - The held block rests at x 420–630, y 265–360 and swings left to x≈310, so the hand box becomes `(300,250,640,360)`. It still goes through the probe rule.
    - The hand box overlaps the hotbar and tooltip, so the probe crops it from HUD-masked frames.
  - *Probe result 2026-11-29* (`runs/pilot/leakage_probe.json`): 5,760 pilot frames (stride 5) from 12 worlds, 6-fold CV by world, latched labels. AUROC for logs / dirt:
    - raw hotbar (positive control) 0.98 / 1.00;
    - masked hotbar 0.35 / 0.40;
    - hand 0.55 / **0.64**;
    - toasts 0.63 / 0.69.
    - **Decision, by the rule: the hand box is masked too.** The monitors use `data/features/mineclip_hand` (HUD band + toasts + hand); `configs/monitors.yaml` points there.
    - Why the masked hotbar is below 0.5: constant inputs make each fold predict its training prior, and pooled out-of-fold scores then anti-correlate with the label. The same effect biases the hand and toast scores down, not up.
- **D5 Inventory screens.** `MaskActionsCallback(inventory=0)` keeps the E-key screen from ever opening. Container screens (from `use` on a chest or crafting table) also show the inventory, so any frame with `is_gui_open` is blanked for the monitor. The pilot counts how often this happens.
- **D6 Labels.** `y_t = 1[count_t ≥ target]`, computed with `count_target_items` (`src/steve_monitor/labels.py`) from `info["inventory"]` at frame t.
  - Recording continues to 1,200 steps after completion.
  - The pilot counts flip-backs (for example, the agent placing dirt).
  - The stopping analysis uses the first completion step.
  - *Correction 2026-11-27:* the pilot found no flip-backs only because it counted them at the old dirt target of 16, which no trial reached. At dirt ≥4 they are common, because STEVE-1 places dirt it has collected (stand-in count `dirt`):
    - 3 of the 12 pilot dirt trials;
    - 35 of the 137 train+val dirt trials that reach the target. 20 of those 35 end below it, and 13.9% of all post-completion dirt steps are below it.
    - Logs never drop back (104 completed train+val trials).
  - **Open, for the team:** keep `y_t = 1[count_t ≥ target]`, or latch it: `y_t = 1[max_{s≤t} count_s ≥ target]`, i.e., "the target has been reached by frame t". Latching raises the dirt positive-step fraction from 31% to 36% (train+val). Recommended: latch. Completion is an event, and the stopping analysis already uses the first completion step.
  - *Decided 2026-11-28 (team): labels latch*, `y_t = 1[max_{s≤t} count_s ≥ target]`, as recommended above. `completion_labels` implements it. `drop_back_count` still counts the drops, and meta.json stores them as `drop_backs` (formerly `label_flips`).
- **D7 Seeds.** MineStudio applies a seed only on the first reset and then clears it.
  - Call `sim.env.seed(S)` before **every** reset.
  - Never use `FastResetCallback`, which stays in one world.
  - The pilot verifies that the same seed gives the same spawn.
- **D8 Monitor input at step t.**
  - Features of frames `t−H+1..t`, left-padded with frame 0.
  - Actions `a_{t−H}..a_{t−1}`, i.e., the actions that produced those frames.
  - Task one-hot, and `t/1200`.
  - PCA reduces the 512-d features to 64-d. It is fit on train worlds only and applied to both models.
  - XGBoost gets the window flattened. The CNN gets it as a sequence: three causal Conv1d layers (Bai et al., 2018), then a linear head on the last step.
- **D9 STEVE-1 conditioning.** Text prompt per task (`configs/tasks.yaml`), `cond_scale` 4.0 (MineStudio's default). Compute the goal embedding once per trial, because MineStudio otherwise re-samples the prior every step (confirm in code).
  - *Confirmed 2026-11-27:* `SteveOnePolicy.forward` calls `prepare_condition` (a fresh prior sample) whenever `mineclip_embeds` is missing from the condition.
  - The collector samples the goal once per trial, under a per-trial torch seed, and passes it with `input_shape="BT*"`. The `"*"` path would re-batch the nested embedding to `[1,1,1,512]`.
- **D10 Evaluation.**
  - Primary metric: step-level F1 per task plus the macro average, at the val-chosen threshold.
  - Also reported: confusion matrices, Brier score, per-step prediction time.
  - Main table rows: time-only, XGB latest, XGB history, CNN latest, CNN history. Each shows mean ± sd over 3 training seeds and a 95% world-bootstrap CI (test worlds resampled, both tasks together).
  - Hypothesis test: paired bootstrap of macro-F1(CNN history) − macro-F1(XGB history).
  - Stopping replay on test: stop at the first step where p ≥ threshold for k consecutive steps, with k chosen on val. Report premature stops, extra steps after the first completion, and misses, against the time-only stop.
- **D11 Protocol frozen at G1 (2026-11-27), from three pilot rounds on the 12 pilot worlds.** Each round had 24 trials of 1,200 steps; completion counts use the provisional label "any `*_log`; `dirt`".

  | Round | Spawn | Guidance | logs ≥4 | dirt ≥16 |
  |---|---|---|---|---|
  | 1 | world spawn | 4.0 | 2/12 | 0/12 |
  | 2 | forest | 4.0 | 2/12 | 0/12 |
  | 3 | forest | **7.0** | **8/12** | 0/12 (max 13) |

  - **Forest spawn for both tasks.** In round 1, 7 of 12 logs trials collected no logs. The spawn is shared so that a world's two trials start from the same point.
  - **Guidance 7.0.** With forest spawn, guidance 4.0 still failed in sight of trees: STEVE-1 wandered off, and all six zero-log trials started next to trees.
  - **Targets: logs ≥4 (unchanged), dirt ≥4 (was 16).** Pilot at guidance 7.0:

    | Target | Completed | First-completion steps | Positive steps |
    |---|---|---|---|
    | logs ≥4 | 8/12 | 310–739 | 37% |
    | dirt ≥4 | 8/12 | 192–1194 | 34% |

    Dirt ≥4 is the value whose completion rate and positive-step fraction match logs, so neither task dominates the macro average. The proposal allowed target changes after the pilot.
  - **Unchanged:** prompts ("chop a tree", "get dirt") and the 1,200-step cap, so the 600k-step budget holds.
  - **Workers: 8.** With CPU rendering, the pilot reached about 89 steps/s in total including resets, so full collection takes about 2 h (well under the 14 h rule). No flip-backs and no GUI-open frames in any pilot round.
  - `data/trials` now holds the round-3 pilot trials; the other rounds are kept in `data/pilot_variants/`.
- **D12 Main collection (2026-11-27).** All 500 study trials (250 worlds × 2 tasks, 1,200 steps each) are recorded under the D11 protocol.
  - First pass: 8 workers, 91.7 min, 466 trials. All 34 failures were `TimeoutError` in `sim.reset()`.
    - MineStudio's socket timeout is 120 s (`SOCKTIME` in `minerl/env/_multiagent.py`). With 8 simulators sharing the CPU, the slowest resets went past it: successful resets took a median of 15 s (p99 74 s, max 93 s).
    - No world failed in both tasks.
  - Retries: 33 of the 34 succeeded with 4 workers (8.5 min), and the last one with 1 worker. Each retry uses the same world seed and policy seed.
    - Retrying doesn't bias the sample. The failure happens before step 0, so it can't depend on how the episode would have gone.
    - Failure records: `runs/collect_main_failures.jsonl`, `runs/collect_retry_failures.jsonl`.
  - Train+val, stand-in count (the official labels wait for `count_target_items`):
    - logs: 52% of trials complete, 24% positive steps;
    - dirt: 68% complete, 31% positive steps.
    - Logs completion is below the pilot's 8/12, but within the noise of 12 trials.
- **D13 This branch is a replication (2026-11-29, team decision).**
  - **Main study:** Chase's pipeline (`main`, `masked-inputs-pilot`).
    - Collection: random spawn, guidance 6 with a `/give` axe or shovel.
    - Inputs: ResNet-18 features; windows of 16 frames 32 steps apart, plus running action totals.
    - Labels can fall back to 0.
    - Its test set was evaluated once, on 2026-11-26.
  - **This branch** is an independent replication. Its worlds share no seed with the main study's. It uses forest spawn, guidance 7.0, MineCLIP features and latched labels (D6).
  - **Primary run** (`configs/monitors.yaml`, run `main`): the analysis fixed in D8–D10 before any data existed, i.e., 32 consecutive frames and at most 6 configs per model, chosen on val.
  - **Secondary run** (`configs/monitors_matched.yaml`, run `matched`): the main study's input design (16 frames, gap 32, running totals) with its selected model sizes (XGBoost depth 4; CNN with 128 channels).
    - Fixed on 2026-11-29, before any monitor was trained on this branch's data.
    - One config per model, so only the thresholds and stopping k come from val.
    - It separates "do the main study's results carry over to other worlds" from our own design choices.
  - Both runs share features, PCA and val/test worlds. Each run evaluates test once, after G2.
  - The report compares conclusions, not raw numbers: whether the learned monitors beat the time rule, CNN vs XGBoost, and history vs the latest frame.
- **D14 Two procedural fixes after the first training pass (2026-11-29, val only; test untouched).**
  - **Stopping k grid widened** from `[1 … 40]` to `[1, 2, 3, 5, 10, 20, 40, 60, 80, 120, 160, 240, 320]`. Every monitor in both runs picked k = 40, the old maximum, so the val optimum lay outside the grid. The objective (fewest premature stops plus misses on val) is unchanged.
  - **The CNN's early stopping checks val every 50 updates instead of once per epoch.**
    - Every CNN fit in both runs had stopped at epoch 0. The CNN-history thresholds were as low as 0.005, a sign of a badly overconfident model.
    - A diagnostic (`scripts/diagnose_cnn_early_stopping.py`, primary run, H = 32) showed why. Training loss falls to 0.07 within the first epoch (~700 updates over 300 highly redundant trials). Val BCE is lowest near update 100 (0.64) and reaches 1.7 by the end of that epoch. Val macro-F1 stays at 0.64–0.66 throughout.
    - So the fix lets early stopping work as specified and mainly affects calibration (Brier), not F1. XGBoost already checks val loss after every tree.
  - Both runs are retrained with these settings; the first pass's results are superseded and were never evaluated on test.
  - Retrained (2026-11-29): the CNN's best checkpoints fall at updates 50–100, with thresholds 0.15–0.34. Val stopping costs now have interior minima (k mostly 80–240; `runs/*/stopping_curves_val.json`).
- **G2 (2026-11-29): results frozen on val.** Configs, thresholds and k come from val; nothing changes after this. Val macro-F1, mean of 3 seeds (`results/replication_val.md`):

  | Monitor | Our design (32 consecutive frames) | Main study's design (16 frames, gap 32, totals) |
  |---|---|---|
  | Time rule | 0.617 | 0.617 |
  | XGBoost latest / history | 0.683 / 0.688 | 0.734 / 0.773 |
  | CNN latest / history | 0.659 / 0.657 | 0.701 / 0.722 |
  | CNN − XGBoost (history), paired | −0.031 [−0.056, −0.004] | −0.052 [−0.101, −0.004] |

  Test is evaluated once per run, from the commit that adds this entry.
- **Test (2026-11-29): evaluated once per run, from `e2e1b62`.** Full write-up: `results/REPLICATION.md`; tables: `results/replication_test.md`.
  - Test macro-F1, history monitors: XGBoost 0.741, CNN 0.714 (main study's design); XGBoost 0.621, CNN 0.606 (our design). Time rule 0.546.
  - **Replicates:** both monitors beat the time rule in every analysis, and CNN − XGBoost is indistinguishable from 0 everywhere (the proposal's hypothesis is not supported).
  - **Differs:** with the main study's design on our worlds, history adds about 0.09 for both models (intervals exclude 0), against about 0.02 (n.s.) in the main study.
- **D15 One pipeline, two scenarios: the equipped scenario is recollected here (2026-11-30, team decision).**
  - The paper presents one pipeline in two scenarios. The equipped results on `masked-inputs-pilot` are no longer used: that data isn't available here, so this pipeline can't reproduce them, and comparing across pipelines confounds scenario with implementation.
  - **Collection** uses this branch's collector with that study's agent setup (`configs/tasks_equipped.yaml`):
    - world spawn; guidance 6.0; prompts "chop tree" and "collect dirt";
    - a wooden axe (logs) or wooden shovel (dirt) given by `/give` before step 0, preceded by `/gamerule sendCommandFeedback false`, so no chat line appears;
    - the tool reaches the inventory at step 3 (smoke test 2026-11-30).
  - **Worlds:** the same 250 study worlds, splits and 12 pilot worlds as the forest scenario. The two scenarios are paired by world.
  - **Analysis, fixed before collection:** the forest pipeline as frozen at G2, unchanged (labels D6, mask D4 including the hand box, MineCLIP + PCA, the D14 procedures), with both designs:
    - `configs/monitors_equipped_long.yaml`: 24 s window, fixed configs;
    - `configs/monitors_equipped_short.yaml`: 1.6 s window, configs searched on val.
    - Thresholds and k come from val; test is evaluated once per design after its val freeze.
  - **Leakage probe:** rerun on the equipped pilot worlds for the report. Every candidate region is already masked, so no decision depends on it.
  - **Scenario comparison, fixed 2026-11-30 before any equipped data:** a paired world bootstrap (2,000 resamples, seed 20261125) that resamples the shared test worlds jointly for both scenarios. For each design it reports:
    - each monitor's macro-F1, forest − equipped;
    - the interaction Δhistory(forest) − Δhistory(equipped), where Δhistory = macro-F1(history) − macro-F1(latest), per model; the same per task as a secondary output.
    - Implementation: `scripts/compare_scenarios.py`, from each run's `predictions_test.npz`.
  - **Mechanism check (descriptive), fixed in advance:** in completed logs trials, the attack steps before the fourth log (median, 10th–90th percentile) in each scenario. The forest-scenario explanation predicts fewer attack steps and a tighter spread with an axe.
  - *Collected 2026-11-30:*
    - All 524 equipped trials. The first pass took 89.7 min for 487 trials.
    - 36 reset timeouts plus 1 step timeout mid-episode. MineStudio's fallback then crashed with `TypeError: Cannot convert np.dtype into a dtype.`
    - All 37 were re-collected with 4 workers (8.2 min). No trial is dropped, so retries can't select trials by outcome.
    - Failure records: `runs/collect_equipped_failures.jsonl`.
  - *Labels:*
    - logs: 101/262 trials complete (39%), 20% positive steps;
    - dirt: 100/262 complete (38%), 23% positive steps;
    - the dirt count drops back in only 2 trials (forest: 46). With a shovel in hand, `use` on grass makes a path block instead of placing dirt.
  - *Leakage probe on the equipped pilot worlds* (AUROC logs / dirt; `results/leakage_probe_equipped.json`):
    - raw hotbar 0.97 / 0.98;
    - masked hotbar 0.50 / 0.21;
    - hand 0.61 / 0.74;
    - toasts 0.46 / 0.49.
    - The hand box would be masked under the rule here too, and it is. Masking the uninformative toast corner costs nothing.
  - *Mechanism check result:*
    - attack steps before the 4th log, median (10th–90th percentile): forest 550 (312–941, 3.0×); equipped 426 (178–907, 5.1×).
    - Fewer with an axe, as predicted. But the spread is *not* tighter: the attack count is a loose progress signal in both scenarios. The explanation "the attack count tracks progress closely in the equipped scenario" is not supported.
  - **G2 for the equipped scenario (2026-11-30): frozen on val** (`results/equipped_{long,short}_val.json`). Val macro-F1, mean of 3 seeds:

    | Monitor | 24 s window | 1.6 s window |
    |---|---|---|
    | Time rule | 0.437 | 0.437 |
    | XGBoost latest / history | 0.659 / 0.672 | 0.605 / 0.621 |
    | CNN latest / history | 0.659 / 0.591 | 0.615 / 0.622 |

    On val, history *hurts* the 24 s CNN here (−0.067 [−0.138, −0.002]). The pipeline is frozen, so this is reported as is. Test is evaluated once per design from the commit that adds this entry.
  - **Test (2026-11-30), evaluated once per design from `bffdfad`.** Full numbers are in `results/equipped_{long,short}_test.json`; the scenario comparison is in `results/scenario_comparison.json`.
    - Equipped test macro-F1:
      - 24 s window: time rule 0.425; XGBoost 0.633 / 0.630 (latest / history); CNN 0.589 / 0.551.
      - 1.6 s window: XGBoost 0.567 / 0.570; CNN 0.544 / 0.566.
    - **Both scenarios:** learned monitors beat the time rule, and every interval excludes 0. The CNN never beats XGBoost: every interval includes 0, and every point estimate is ≤ 0.
    - **Pre-registered interaction, 24 s window**, Δhistory(forest) − Δhistory(equipped):
      - XGBoost +0.095 [+0.044, +0.147]; CNN +0.133 [+0.068, +0.197];
      - logs +0.144 [+0.062, +0.242] and +0.173 [+0.062, +0.286];
      - dirt +0.046 [−0.006, +0.106] and +0.093 [+0.017, +0.164].
    - 1.6 s window: no interaction (+0.017, −0.007).
    - Explanations checked:
      - the pre-registered attack-count explanation is not supported (see above);
      - an exploratory displacement check: median horizontal movement over 24 s in logs trials is 0.6 blocks equipped vs 0.4 forest, so "the agent moves away" is not supported either.
    - The mechanism stays open: the scenarios bundle spawn, tool, guidance and prompt.
  - The paper (`paper/`) reports this two-scenario study only.

## What we changed from the proposal, and why

| Change | Why | Cost |
|---|---|---|
| Mask the held item, toasts and container screens, not only the hotbar | They show items too (advisor: "any other HUD element showing items") | ~0 |
| Leakage probe with a positive control (raw hotbar → label) | Shows the probe can detect a leak, so "masked region ≈ chance" means something. We found no prior paper reporting this ablation | ~1 h |
| Count all six overworld log species | A birch forest gives `birch_log`; counting `oak_log` alone would mislabel | ~0 |
| Re-seed before every reset | MineStudio quirk (D7); without it, worlds aren't reproducible | ~0 |
| Pilot worlds disjoint from the study worlds | Pilot decisions never see val or test worlds | ~0 |
| PCA to 64-d, fit on train | Keeps flattened windows tractable for XGBoost, with the same input for both models | ~0 |
| **Offline stopping replay** in place of the online stretch goal | A monitor can't affect the agent before it stops it, so replaying recorded trials gives exactly the online stop times | ~2 h |
| Paired bootstrap of the F1 difference | The hypothesis is about a difference, so that CI is the test | ~0.5 h |
| *Optional:* best config retrained on unmasked frames | Shows how much F1 the HUD leak would fake | ~1 h, only after G2 |

Not doing: online stopping runs, extra tasks or encoders, any change to STEVE-1.

## Pilot checklist (G1)

- [x] Throughput → 8 workers, about 89 steps/s in total with CPU rendering (D1, D11)
- [x] Same seed → same spawn and first frame (D7). Verified 2026-11-27: seed 32722623 reset twice gave the identical spawn (674.5, 63.0, −709.5).
- [x] Completion rates and completion steps → targets logs ≥4, dirt ≥4 (D11)
- [x] Flip-backs: none at dirt ≥16, an empty check because no trial reached 16; at dirt ≥4, 3/12 pilot trials (D6). GUI-open frames: none. Toasts: yes, recipe and tutorial (D4)
- [x] Mask calibration on real frames (D4)
- [x] Leakage probes (2026-11-29): the raw hotbar leaks (AUROC 0.98–1.00), the masked hotbar doesn't, and the hand and toasts pass the 0.60 rule, so both are masked (D4)
- [x] Guidance check instead of a second prompt: guidance 4.0 vs 7.0 was the decisive lever (D11)
- [x] Protocol frozen (D11); exact environment saved to `requirements-lock.txt`
- [x] Data-volume rule: about 2 h projected, so all 250 worlds are kept

## Risks

- **R1 The simulator or STEVE-1 fails under WSL2 by G0.** First try the original STEVE-1 repo (MineRL 1.0) in the same WSL2 setup. If that also fails, send the one message to the advisor.
- **R2 The compiled engine ignores seeds.** Then every trial is its own world. Keep the seed-id pairing for the splits and say so in the report.

## Data contract

Shared by the collection code and the modeling code. `T` = 1,200; frame `t` is what the agent sees before choosing action `a_t`.

```
data/trials/{task}/{seed}/
  frames.mp4   640x360 POV with HUD (unmasked; masking happens at feature time), 20 fps, T frames
  steps.npz    written by the collector (scripts/collect.py):
               actions       float32[T,A]  executed env action a_t; column names in meta.json
               gui_open      bool[T]
               player_pos    float32[T,5]  x, y, z, pitch, yaw (error analysis only)
               inv_counts    int16[T,K]    raw quantity of each item in meta.json inv_items (never an input)
               added by scripts/make_labels.py (rerunnable if the label definition changes):
               target_count  int16[T]      items toward the target at frame t (labels only, never an input)
               label         uint8[T]      1 from the first step with target_count >= target on (latched, D6)
  meta.json    seed, task, split, prompt, cond_scale, T, inv_items, action_columns, minestudio,
               weights_revision, git_commit, timing; + target, first_completion_step, drop_backs,
               positive_fraction
data/features/{encoder}/{task}/{seed}.npy   float16[T, D]: per-frame features of masked frames
                                            (scripts/extract_features.py; mask recorded in mask.json)
```
