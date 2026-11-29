# Main study vs replication (test)

Macro-F1 (mean over 3 training seeds) with the 95% world-bootstrap interval; per-task F1 below. Each study evaluates its own worlds, so compare conclusions, not decimals.

| Monitor | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| Time rule | 0.507 [0.41, 0.59] | 0.546 [0.46, 0.62] | 0.546 [0.46, 0.62] |
| XGBoost, latest frame | 0.607 [0.50, 0.69] | 0.600 [0.52, 0.67] | 0.649 [0.57, 0.71] |
| XGBoost, history | 0.624 [0.53, 0.70] | 0.621 [0.54, 0.69] | 0.741 [0.66, 0.80] |
| CNN, latest frame | 0.618 [0.52, 0.70] | 0.591 [0.51, 0.66] | 0.619 [0.54, 0.69] |
| CNN, history | 0.636 [0.52, 0.73] | 0.606 [0.53, 0.67] | 0.714 [0.63, 0.78] |

Per-task F1 (logs / dirt):

| Monitor | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| Time rule | 0.48 / 0.53 | 0.44 / 0.65 | 0.44 / 0.65 |
| XGBoost, latest frame | 0.53 / 0.68 | 0.49 / 0.71 | 0.51 / 0.78 |
| XGBoost, history | 0.56 / 0.69 | 0.51 / 0.73 | 0.68 / 0.80 |
| CNN, latest frame | 0.58 / 0.66 | 0.50 / 0.68 | 0.50 / 0.74 |
| CNN, history | 0.61 / 0.66 | 0.52 / 0.70 | 0.66 / 0.77 |

Paired macro-F1 differences, same resampled worlds for both sides (* = interval excludes 0):

| Difference | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| CNN - XGBoost (history) | +0.012 [-0.067, +0.085] | -0.014 [-0.042, +0.011] | -0.026 [-0.078, +0.024] |
| XGBoost: history - latest | +0.017 [-0.007, +0.042] | +0.020 [+0.010, +0.031] * | +0.092 [+0.053, +0.135] * |
| CNN: history - latest | +0.018 [-0.030, +0.067] | +0.015 [-0.003, +0.031] | +0.095 [+0.056, +0.138] * |
| XGBoost history - time rule | +0.117 [+0.052, +0.180] * | +0.074 [+0.046, +0.103] * | +0.194 [+0.129, +0.259] * |
| CNN history - time rule | +0.128 [+0.054, +0.193] * | +0.060 [+0.019, +0.094] * | +0.168 [+0.110, +0.222] * |

## How the studies differ

| | Main study | Replication, our design | Replication, main study's design |
|---|---|---|---|
| Worlds | its own 250 | 250 others (no shared seed) | same as our design |
| Spawn, agent | random spawn; guidance 6; `/give` axe or shovel | forest spawn; guidance 7; empty hands | same |
| Labels | count ≥ 4 at each step | stay 1 after the first time count ≥ 4 | same |
| Mask | hotbar band + pop-ups | HUD band + toasts + held item (leakage probe) | same |
| Encoder | ResNet-18 | MineCLIP image tower, PCA to 64 | same |
| History | 16 frames, 32 steps apart, + running action totals | 32 consecutive frames | 16 frames, 32 apart, + running totals |
| Configs | 6 per model, chosen on val | ≤ 6 per model, chosen on val | fixed: XGBoost depth 4, CNN 128 channels |
