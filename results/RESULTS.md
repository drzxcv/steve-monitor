# Results: one pipeline, two scenarios

STEVE-1 collects four logs or four dirt in two scenarios recorded on the same 250 worlds:

- **Equipped:** world spawn, a wooden axe or shovel at the start, guidance 6.
- **Forest:** forest spawn, empty hands, guidance 7.

One frozen pipeline analyzes both scenarios: MineCLIP features of masked frames, XGBoost vs a causal CNN, a 24 s and a 1.6 s input window. Everything was chosen on validation worlds, and test was evaluated once per scenario and design. Decisions are in `docs/PLAN.md` (D13–D15). The paper is `paper/main.pdf`.

## Test macro-F1 (mean of 3 seeds, 95% world-bootstrap interval)

| Monitor | Equipped, 24 s | Equipped, 1.6 s | Forest, 24 s | Forest, 1.6 s |
|---|---|---|---|---|
| Time rule | 0.425 [0.34, 0.50] | 0.425 [0.34, 0.50] | 0.546 [0.46, 0.62] | 0.546 [0.46, 0.62] |
| XGBoost, latest | 0.633 [0.53, 0.72] | 0.567 [0.47, 0.65] | 0.649 [0.57, 0.71] | 0.600 [0.52, 0.67] |
| XGBoost, history | 0.630 [0.52, 0.72] | 0.570 [0.47, 0.66] | **0.741** [0.66, 0.80] | 0.621 [0.54, 0.69] |
| CNN, latest | 0.589 [0.49, 0.67] | 0.544 [0.45, 0.63] | 0.619 [0.54, 0.69] | 0.591 [0.51, 0.66] |
| CNN, history | 0.551 [0.44, 0.65] | 0.566 [0.47, 0.65] | 0.714 [0.63, 0.78] | 0.606 [0.53, 0.67] |

## Findings

1. **Learned monitors beat waiting** in both scenarios and both designs (paired intervals all exclude 0).
2. **The CNN never beats XGBoost.** CNN − XGBoost (history) is −0.079, −0.004, −0.026 and −0.014, and no interval excludes 0. The proposal's hypothesis is not supported.
3. **The value of history depends on the scenario** (pre-registered, paired by world):
   - With the 24 s window, history adds +0.09 in the forest scenario and nothing in the equipped one.
   - The interaction is +0.095 [+0.044, +0.147] for XGBoost and +0.133 [+0.068, +0.197] for the CNN, mostly on logs.
   - With the 1.6 s window there is no interaction.
4. **Where:** in the forest scenario, the 24 s monitors recognize a completion soon after it happens. In the equipped scenario misses persist, above all for the CNN on logs.
5. **Why is open.** Two candidate explanations don't hold:
   - Attack count as a progress signal (pre-registered): equipped agents need fewer attack steps before the 4th log, but with a wider spread.
   - Moving away (exploratory): agents move about as little in both scenarios.
6. **Leakage:** the raw hotbar predicts the label at AUROC 0.97–1.00 in both scenarios. The mask removes it, and the held-item box passes the 0.60 rule in both, so it is masked too.

## Files

- `{equipped,forest}_{long,short}_{val,test}.json`: `evaluate.py` output per scenario and design.
- `scenario_comparison.json`: paired cross-scenario bootstrap (`scripts/compare_scenarios.py`).
- `leakage_probe_{equipped,forest}.json`: pilot leakage probes.
- `{equipped,forest}_trials.csv`: per-trial outcomes (completion step, drop-backs, attack steps).
- `figures/mask.png`: the mask on a pilot frame.
