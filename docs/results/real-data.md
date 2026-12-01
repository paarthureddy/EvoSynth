# Real-Data Study

The surrogate benchmark is the main evidence; this study checks that its conclusions hold with real training on real data.

## Set-up

| Item | Setting |
|---|---|
| Datasets | Covertype (accuracy), Adult (ROC AUC), Poker Hand (accuracy), HIGGS (ROC AUC) |
| Seed | 42 (one seed: differences under about 0.2 points are ties) |
| Search | 10,000 search rows, 2-fold CV, 500 evaluations |
| Selection and refit | The same confirm-before-select and refit on the train rows for every tuner; one score on the held-out test rows |
| Methods | EvoSynth (cost-aware, shared, without feature engineering), random search, Optuna TPE, Nevergrad NGOpt (500 evaluations each); FLAML with the same wall time; untuned models |

## Held-out test scores

Test score (%) / search minutes, with **one evaluation thread** for every tuner:

| Method | Covertype (acc.) | Adult (AUC) | Poker Hand (acc.) | HIGGS (AUC) |
|---|---|---|---|---|
| Best untuned model | 89.77 | 92.92 | 75.92 | 80.16 |
| FLAML | 92.53 | **93.13** | 94.96 | **80.87** |
| Random search | 93.89 / 42 | 92.98 / 19 | 99.30 / 39 | 79.72 / 42 |
| Optuna TPE | 93.87 / 50 | 92.95 / 3 | **99.43** / 51 | 79.34 / 8 |
| Nevergrad NGOpt | **93.95** / 49 | 92.93 / 14 | 99.27 / 26 | 79.59 / 37 |
| **EvoSynth** (cost-aware) | 93.85 / 49 | 92.96 / 6 | 99.22 / 36 | 79.66 / 33 |

Best EvoSynth variant on each dataset (with its default number of threads):

| Dataset | Best EvoSynth variant | Best other tuner | Best overall |
|---|---|---|---|
| Covertype | 93.89 | NGOpt 93.95 | NGOpt 93.95 |
| Adult | 93.06 (no feature engineering) | Random search 92.98 | FLAML 93.13 |
| Poker Hand | 99.31 (cost-aware) | Optuna 99.43 | Optuna 99.43 |
| HIGGS | 79.93 (no feature engineering) | Random search 79.72 | FLAML 80.87 |

* **EvoSynth is within 0.12 points of the best other tuner on every dataset**, and the best tuner on Adult and HIGGS. With one seed, these are ties.
* **On HIGGS, FLAML and untuned LightGBM (80.16) beat every tuner.** With only 10,000 search rows, tuning on HIGGS overfits.
* **Feature engineering matters.** Without it, Covertype falls 1.3 points and Poker Hand 30.
* **Model choice matters most on Covertype:** the tuned searches are 4 points above the best untuned model; on Adult, where default boosting is already strong, they gain almost nothing.

## Search time {#search-time}

| Dataset | EvoSynth, 1 thread | Optuna TPE | Random search | NGOpt |
|---|---|---|---|---|
| Covertype | 2,936 s | 2,987 s | **2,547 s** | 2,929 s |
| Adult | 383 s | **195 s** | 1,145 s | 829 s |
| Poker Hand | 2,183 s | 3,077 s | 2,310 s | **1,540 s** |
| HIGGS | 1,999 s | **495 s** | 2,492 s | 2,241 s |
| **Total** | 7,502 s (125 min) | **6,754 s** (113 min) | 8,494 s (142 min) | 7,540 s (126 min) |

**No wall-clock win.** EvoSynth is 2nd of 4 on three datasets and 3rd on Covertype. Its default runs evaluate 8 candidates in parallel, which made its times look 2–4× shorter in earlier comparisons; that is an engineering speed-up the other tuners could use too, so the fair comparison uses one thread for everyone.

The one-thread runs chose a different model than the 8-thread runs on Covertype, Poker Hand and HIGGS (test scores 0.05–0.11 points apart), because the cost-aware reward uses measured time, which depends on the machine and on parallelism.

## Cost of the final model

Prediction latency for one row (ms) / model size (MB):

| Dataset | Best EvoSynth | Optuna TPE | Random search |
|---|---|---|---|
| Covertype | 9.6 / 361 (shared) | 10.4 / 456 | 16.7 / 702 |
| Adult | 0.27 / 0.4 | 0.27 / 0.3 | 0.92 / 2.2 |
| Poker Hand | 1.09–1.77 / 3.6–4.1 | 0.91 / 4.7 | 0.56 / 2.7 |
| HIGGS | 0.45 / 1.1 | 0.44 / 0.9 | 0.46 / 1.5 |

Mixed: on Covertype the shared variant gives the smallest and fastest tuned model; on Poker Hand EvoSynth's models are slower per row; on Adult and HIGGS they are similar.

## A bug found and fixed on Poker Hand

The first Poker Hand runs scored anywhere from 69% to 99% on test for near-identical configurations. The cause was LightGBM's default `min_child_weight` (0.001): the rarest classes have 1 and 14 training rows, which drove leaf values to extremes and stopped training at 12–35 trees. With `min_child_weight` 0.1 every LightGBM configuration scores 99.2–99.3%. The Poker Hand runs were redone; Adult and HIGGS did not change. The old runs are kept in the release under `superseded/`.

## The v2 run {#the-v2-run}

The first run of the corrected system (v2, 27 November 2026) covered Covertype and Adult with seed 42. EvoSynth then evaluated with 8 threads and the baselines with one, so its search times are **not** comparable.

| Method | Covertype accuracy | Adult ROC AUC |
|---|---|---|
| Untuned XGBoost / LightGBM / RandomForest / ExtraTrees | 85.58 / 84.69 / 89.09 / 89.77 | 92.70 / 92.92 / 90.74 / 89.15 |
| FLAML | 92.53 | **93.13** |
| Random search | **93.89** | 92.98 |
| Optuna TPE | 93.87 | 92.95 |
| EvoSynth | **93.89** | 92.96 |

EvoSynth tied random search and Optuna and selected the right family on each dataset: ExtraTrees with interaction features on Covertype, XGBoost on Adult. On Covertype every good search builds the same effective model (forests are capped at 150 trees during search, and depth and feature sampling follow from the genes), so they reach the same score.

**Optimizer ablation (Covertype, 500 evaluations each, best search CV):** GA 82.21, PSO 82.35, DE 82.34, CMA-ES 82.35, EvoSynth 82.35. EvoSynth matched the best single optimizer without knowing which it was.

**Speed-up from parallel evaluation** (the same 40 configurations, 12-thread CPU): sequential 255.6 s; with early stopping 219.0 s (1.17×); 12 threads 43.7 s (5.85×); both 41.9 s (**6.10×**).

**Architecture search:** on Fashion-MNIST (160 evaluations, 2 epochs each on 10,000 images), EvoSynth reached **81.8%** validation accuracy with no change to the engine.
