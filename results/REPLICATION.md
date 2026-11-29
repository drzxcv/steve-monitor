# Replication of the main study

The main study (Chase, branch `masked-inputs-pilot`) trains XGBoost and a causal CNN to recognize when STEVE-1 has collected 4 logs or 4 dirt. This branch repeats it on an independent collection: 250 other worlds, other collection choices, and its own code (PLAN.md D13). The test sets were each evaluated once, after the configurations, thresholds and stopping rules were frozen on validation (G2, commit `e2e1b62`).

Files: `replication_test.md` (full side-by-side tables), `replication_dataset.md`, `main_results_test.json` and `matched_results_test.json` (every number, per seed), `leakage_probe_pilot.json`, `figures/mask.png`.

## What differs from the main study

| | Main study | Replication |
|---|---|---|
| Worlds | 250 (150/50/50) | 250 others, no shared seed (150/50/50) |
| Agent | random spawn, guidance 6, `/give` axe or shovel | forest spawn, guidance 7, empty hands |
| Label | count ≥ 4 at that step | 1 from the first step with count ≥ 4 onward ("has completed") |
| Mask | hotbar band, pop-ups | HUD band, toasts, held item (chosen by a leakage probe) |
| Frame features | ResNet-18 | MineCLIP image tower (Minecraft-specific), PCA to 64 |

Two replication analyses share these data:
- **Main study's design:** 16 frames 32 steps apart (24 s) plus running action totals, XGBoost depth 4, CNN with 128 channels. There is no config search, so validation only sets thresholds and the stopping rule.
- **Our design**, fixed in PLAN.md before any data existed: 32 consecutive frames (1.6 s), no action totals, at most 6 configs per model, chosen on validation.

## Data

| Split | Logs: reach 4 | Dirt: reach 4 | Positive steps (logs / dirt) |
|---|---|---|---|
| train | 78/150 (52%) | 104/150 (69%) | 23% / 35% |
| val | 26/50 (52%) | 33/50 (66%) | 26% / 39% |
| test | 18/50 (36%) | 33/50 (66%) | 19% / 39% |

In 43 dirt trials, STEVE-1 placed dirt it had collected and the count fell back below 4. Under the step-wise label of the main study, such steps would return to 0. Logs never fell back.

## Leakage probe (pilot worlds, before training)

A classifier sees one screen region alone and predicts the label, cross-validated by world. AUROC (logs / dirt): raw hotbar 0.98 / 1.00 (the positive control: the probe can find a leak), masked hotbar 0.35 / 0.40, held-item box 0.55 / 0.64, toasts 0.63 / 0.69. Under the pre-registered rule (mask a region if AUROC ≥ 0.60), the held item and toasts were masked as well as the HUD.

## Results (test, macro-F1, mean of 3 seeds, 95% world-bootstrap interval)

| Monitor | Main study | Replication, main study's design | Replication, our design |
|---|---|---|---|
| Time rule | 0.507 [0.41, 0.59] | 0.546 [0.46, 0.62] | 0.546 [0.46, 0.62] |
| XGBoost, latest frame | 0.607 [0.50, 0.69] | 0.649 [0.57, 0.71] | 0.600 [0.52, 0.67] |
| XGBoost, history | 0.624 [0.53, 0.70] | **0.741** [0.66, 0.80] | 0.621 [0.54, 0.69] |
| CNN, latest frame | 0.618 [0.52, 0.70] | 0.619 [0.54, 0.69] | 0.591 [0.51, 0.66] |
| CNN, history | 0.636 [0.52, 0.73] | 0.714 [0.63, 0.78] | 0.606 [0.53, 0.67] |

Paired differences (same resampled worlds on both sides; * = interval excludes 0):

| Difference | Main study | Replication, main study's design | Replication, our design |
|---|---|---|---|
| CNN − XGBoost (history) | +0.012 [−0.067, +0.085] | −0.026 [−0.078, +0.024] | −0.014 [−0.042, +0.011] |
| XGBoost: history − latest | +0.017 [−0.007, +0.042] | +0.092 [+0.053, +0.135] * | +0.020 [+0.010, +0.031] * |
| CNN: history − latest | +0.018 [−0.030, +0.067] | +0.095 [+0.056, +0.138] * | +0.015 [−0.003, +0.031] |
| XGBoost history − time rule | +0.117 [+0.052, +0.180] * | +0.194 [+0.129, +0.259] * | +0.074 [+0.046, +0.103] * |
| CNN history − time rule | +0.128 [+0.054, +0.193] * | +0.168 [+0.110, +0.222] * | +0.060 [+0.019, +0.094] * |

## What replicates

1. **Learned monitors beat waiting.** In all three analyses, both history monitors beat the time rule, and every interval excludes 0.
2. **CNN vs XGBoost: no detectable difference.** All three intervals include 0, so the proposal's hypothesis (CNN > XGBoost) is not supported. If anything the trees lead: on validation, XGBoost beat the CNN in both replication runs (−0.052 and −0.031, intervals excluding 0).

## What does not replicate

3. **The value of history.** With the main study's own design on our worlds, history adds about 0.09 macro-F1 to both models, and both intervals are well clear of 0. In the main study the gain was about 0.02 and not distinguishable from 0. This comparison can't separate the explanations. Candidates:
   - Labels that stay 1 after completion reward remembering earlier evidence.
   - Forest spawns make progress visible on screen for longer.
   - Masking the held item removes a cue that helps latest-frame models in the main study.
4. **Window length matters more than model family.** Our own design, with 1.6 s of consecutive frames, scores 0.12 below the main study's design on the same data (XGBoost history 0.621 vs 0.741). A short window sees too little of the task to help much (+0.02 at most).

## Stopping replay (test; threshold and k chosen on validation)

A monitor stops the episode at the first step where its probability has stayed above the threshold for k consecutive steps. The time rule stops every trial at a fixed step, including the 49 trials that never complete, so 70% of its stops are premature. With the main study's design:
- XGBoost-history stops prematurely in 16% of trials and misses 21% of completions (median 305 steps late).
- CNN-history: 23% premature, 18% missed (median 180 steps late).
- The time rule: 70% premature, 0% missed (median 147 steps late among completed trials stopped after completion).

Monitors trade most premature stops for some misses and later stops.

## Caveats

- **Different test worlds.** Each study has its own test worlds, so compare conclusions, not decimals. Fewer replication test worlds reached 4 logs (36%, against 52% in train/val), which lowers logs F1 for every monitor.
- **Prediction time.** Per-step time is one window on one RTX 4090: XGBoost 0.24 ms, CNN 0.52 ms. Both are far below the 50 ms of a game step.
- **Two procedural fixes before test** (PLAN.md D14, decided on validation):
  - The CNN's early stopping checks validation every 50 updates. Once per epoch kept an overconfident first-epoch model.
  - The stopping-k grid was widened past 40, where every monitor had landed.
  - The first training pass was never evaluated on test.
