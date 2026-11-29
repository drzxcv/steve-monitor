# Main study vs replication (val)

Macro-F1 (mean over 3 training seeds) with the 95% world-bootstrap interval; per-task F1 below. Each study evaluates its own worlds, so compare conclusions, not decimals.

| Monitor | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| Time rule | 0.536 | 0.617 [0.53, 0.68] | 0.617 [0.53, 0.68] |
| XGBoost, latest frame | 0.662 | 0.683 [0.60, 0.74] | 0.734 [0.66, 0.79] |
| XGBoost, history | 0.704 | 0.688 [0.61, 0.75] | 0.773 [0.70, 0.83] |
| CNN, latest frame | 0.605 | 0.659 [0.59, 0.72] | 0.701 [0.63, 0.76] |
| CNN, history | 0.667 | 0.657 [0.58, 0.71] | 0.722 [0.64, 0.78] |

Per-task F1 (logs / dirt):

| Monitor | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| Time rule | — | 0.57 / 0.66 | 0.57 / 0.66 |
| XGBoost, latest frame | — | 0.65 / 0.71 | 0.66 / 0.81 |
| XGBoost, history | — | 0.66 / 0.72 | 0.74 / 0.80 |
| CNN, latest frame | — | 0.63 / 0.69 | 0.64 / 0.76 |
| CNN, history | — | 0.62 / 0.70 | 0.66 / 0.78 |

Paired macro-F1 differences, same resampled worlds for both sides (* = interval excludes 0):

| Difference | Main study (Chase) | Replication, our design | Replication, main study's design |
|---|---|---|---|
| CNN - XGBoost (history) | — | -0.031 [-0.056, -0.004] * | -0.052 [-0.101, -0.004] * |
| XGBoost: history - latest | — | +0.005 [-0.007, +0.018] | +0.039 [+0.010, +0.069] * |
| CNN: history - latest | — | -0.001 [-0.021, +0.017] | +0.021 [-0.018, +0.058] |
| XGBoost history - time rule | — | +0.071 [+0.028, +0.111] * | +0.156 [+0.089, +0.222] * |
| CNN history - time rule | — | +0.040 [-0.011, +0.089] | +0.105 [+0.035, +0.168] * |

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
