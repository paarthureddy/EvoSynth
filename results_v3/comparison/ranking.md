# Ranking by held-out test score

## adult (roc_auc)

| Rank | Before (results v2) | Test | After (v3) | Test |
| --- | --- | --- | --- | --- |
| 1 | FLAML | 93.13 | FLAML (carried over) | 93.13 |
| 2 | Random Search | 92.98 | EvoSynth (nofe) | 93.06 |
| 3 | EvoSynth (search_full) | 92.96 | EvoSynth (shared) | 93.00 |
| 4 | Optuna TPE | 92.95 | Random Search (carried over) | 92.98 |
| 5 | Default LightGBM | 92.92 | EvoSynth (cost) | 92.96 |
| 6 | Default XGBoost | 92.70 | EvoSynth (cost_seq) | 92.96 |
| 7 | Default RandomForest | 90.74 | EvoSynth (search_full) (carried over) | 92.96 |
| 8 | Default ExtraTrees | 89.15 | Optuna TPE (carried over) | 92.95 |
| 9 |  |  | Nevergrad NGOpt | 92.93 |
| 10 |  |  | Default LightGBM (carried over) | 92.92 |
| 11 |  |  | Default XGBoost (carried over) | 92.70 |
| 12 |  |  | Default RandomForest (carried over) | 90.74 |
| 13 |  |  | Default ExtraTrees (carried over) | 89.15 |

## covertype (accuracy)

| Rank | Before (results v2) | Test | After (v3) | Test |
| --- | --- | --- | --- | --- |
| 1 | EvoSynth (search_full) | 93.89 | Nevergrad NGOpt | 93.94 |
| 2 | Random Search | 93.89 | EvoSynth (cost) | 93.89 |
| 3 | Optuna TPE | 93.87 | EvoSynth (search_full) (carried over) | 93.89 |
| 4 | FLAML | 92.53 | EvoSynth (shared) | 93.89 |
| 5 | Default ExtraTrees | 89.77 | Random Search (carried over) | 93.89 |
| 6 | Default RandomForest | 89.09 | Optuna TPE (carried over) | 93.87 |
| 7 | Default XGBoost | 85.58 | EvoSynth (cost_seq) | 93.85 |
| 8 | Default LightGBM | 84.69 | EvoSynth (nofe) | 92.63 |
| 9 |  |  | FLAML (carried over) | 92.53 |
| 10 |  |  | Default ExtraTrees (carried over) | 89.77 |
| 11 |  |  | Default RandomForest (carried over) | 89.09 |
| 12 |  |  | Default XGBoost (carried over) | 85.58 |
| 13 |  |  | Default LightGBM (carried over) | 84.69 |

## higgs (roc_auc)

| Rank | Before (results v2) | Test | After (v3) | Test |
| --- | --- | --- | --- | --- |
| 1 |  |  | FLAML | 80.87 |
| 2 |  |  | Default LightGBM | 80.16 |
| 3 |  |  | EvoSynth (nofe) | 79.93 |
| 4 |  |  | EvoSynth (search_full) | 79.92 |
| 5 |  |  | EvoSynth (cost) | 79.77 |
| 6 |  |  | Random Search | 79.72 |
| 7 |  |  | EvoSynth (cost_seq) | 79.66 |
| 8 |  |  | Nevergrad NGOpt | 79.59 |
| 9 |  |  | Default XGBoost | 79.50 |
| 10 |  |  | Optuna TPE | 79.34 |
| 11 |  |  | EvoSynth (shared) | 79.31 |
| 12 |  |  | Default RandomForest | 78.98 |
| 13 |  |  | Default ExtraTrees | 76.65 |

## poker_hand (accuracy)

| Rank | Before (results v2) | Test | After (v3) | Test |
| --- | --- | --- | --- | --- |
| 1 |  |  | Optuna TPE | 99.43 |
| 2 |  |  | EvoSynth (cost) | 99.31 |
| 3 |  |  | Random Search | 99.30 |
| 4 |  |  | Nevergrad NGOpt | 99.27 |
| 5 |  |  | EvoSynth (shared) | 99.26 |
| 6 |  |  | EvoSynth (cost_seq) | 99.22 |
| 7 |  |  | EvoSynth (search_full) | 99.22 |
| 8 |  |  | FLAML | 94.96 |
| 9 |  |  | Default XGBoost | 75.92 |
| 10 |  |  | EvoSynth (nofe) | 69.25 |
| 11 |  |  | Default RandomForest | 65.00 |
| 12 |  |  | Default ExtraTrees | 60.83 |
| 13 |  |  | Default LightGBM | 60.59 |
