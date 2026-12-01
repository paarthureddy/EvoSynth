# Results

The full results, with every table and how it was produced, are in the [results report](https://github.com/paarthureddy/EvoSynth/blob/todos/results_v3/REPORT.md) and in handbook chapter 08b. This page summarises them.

## The question

Does an online portfolio of evolutionary optimizers match the best single one without knowing it in advance, and in what does it pay: accuracy, compute or time?

## Surrogate benchmark (main evidence)

| Item | Setting |
|---|---|
| Tasks | 12 classification tasks from YAHPO Gym: 6 `rbv2_super` (39 dimensions, six learners), 3 `rbv2_xgboost` (15), 3 `rbv2_ranger` (9) |
| Noise | The surrogate's prediction is the test score; methods see it plus Gaussian noise of 0.36 points, the level measured on our real datasets |
| Budget | 500 evaluations per run, the same confirm-before-select for every method; seeds 0–4 (1,080 runs) |
| Methods | 18: four EvoSynth variants, each optimizer alone, Nevergrad NGOpt / DE / PSO / CMA (two parametrizations), Optuna TPE, random search |
| Statistics | Mean ranks, Friedman and Nemenyi; Wilcoxon over tasks with Holm correction; compute compared task by task (total compute, expected running time to a target) |

**Accuracy** (mean rank over 12 tasks; win/tie/loss and Holm-corrected p of EvoSynth with the cost-aware reward against each method):

| Method | Mean rank | Mean test | W/T/L | p |
|---|---|---|---|---|
| DE alone | 3.83 | 90.73 | 3/2/7 | 1.00 |
| EvoSynth, shared population | 4.83 | 90.63 | 5/1/6 | 1.00 |
| **EvoSynth (cost-aware)** | **5.17** | **90.72** | – | – |
| PSO alone | 5.25 | 90.93 | 5/1/6 | 1.00 |
| Optuna TPE | 10.75 | 89.50 | 10/1/1 | **0.029** |
| GA alone | 11.50 | 89.23 | 10/1/1 | **0.029** |
| Random search | 12.92 | 88.35 | 10/2/0 | **0.021** |
| Nevergrad NGOpt | 14.92 | 87.90 | 11/1/0 | **0.008** |

EvoSynth is level with the best single optimizers and significantly better than the standard tuners. It does not pick the best optimizer per task: PSO was best alone on 6 tasks, DE on 5, GA on 1.

**Compute** (per task: EvoSynth's total training compute ÷ the other method's, geometric mean over 12 tasks):

| Seeds | Against | Ratio | Tasks less / more | p | Score difference |
|---|---|---|---|---|---|
| 0–4 | DE alone | **0.77** | 11 / 1 | 0.002 | −0.01 |
| 0–4 | PSO alone | 0.76 | 8 / 4 | 0.18 | −0.20 |
| 5–9 (fresh) | DE alone | **0.73** | 10 / 2 | 0.034 | −0.06 |
| 5–9 (fresh) | PSO alone | 1.30 | 3 / 9 | 0.11 | +0.46 |

Against DE, EvoSynth uses about a quarter less compute at the same accuracy. Because this was found after looking at the data, DE and PSO were re-run on fresh seeds under a decision rule written down beforehand, and the result held. Against PSO there is no consistent difference, and compute to reach a target score is not significantly lower against DE, PSO or Optuna.

::: tip Correction
An earlier version of the results report claimed "2.5–4× less compute to target than DE". That figure pooled all 12 tasks, so a few expensive tasks dominated it; compared task by task it does not hold.
:::

## Real-data case study

Seed 42; held-out test score (%) / search minutes with **one evaluation thread** for every tuner, 500 evaluations:

| Method | Covertype (acc.) | Adult (AUC) | Poker Hand (acc.) | HIGGS (AUC) |
|---|---|---|---|---|
| Best untuned model | 89.77 | 92.92 | 75.92 | 80.16 |
| FLAML | 92.53 | **93.13** | 94.96 | **80.87** |
| Random search | 93.89 / 42 | 92.98 / 19 | 99.30 / 39 | 79.72 / 42 |
| Optuna TPE | 93.87 / 50 | 92.95 / 3 | **99.43** / 51 | 79.34 / 8 |
| Nevergrad NGOpt | **93.95** / 49 | 92.93 / 14 | 99.27 / 26 | 79.59 / 37 |
| **EvoSynth** (cost-aware) | 93.85 / 49 | 92.96 / 6 | 99.22 / 36 | 79.66 / 33 |

EvoSynth is within 0.21 points of the best other tuner everywhere (one seed, so these are ties). There is **no wall-clock win**: with one thread each, its total search time (125 min) lies between Optuna's (113) and random search's (142).

## Limitations

* The benchmark scores and costs are surrogate predictions.
* Twelve tasks give the tests little power.
* The compute advantage is against DE only, not against PSO.
* The real-data study uses one seed, and the cost-aware reward uses measured time there, so its search path depends on the machine.

## The v2 run (Covertype and Adult)

These are the results of the first full run of the corrected engine (the `smoke` plan: seed 42, Covertype and Adult, an optimizer ablation, a speed-up benchmark and NAS), published on Zenodo v2.1.0. EvoSynth then evaluated with 8 threads and the baselines with one, so the search times below are not comparable.

::: warning One seed
Every number on this page comes from a single seed. Differences of a few hundredths of a point between the tuned methods are ties until they are repeated over several seeds.
:::

### Protocol

| Item | Setting |
|---|---|
| Datasets | **Covertype** (581,012 rows, 7 classes, accuracy) and **Adult** (48,842 rows, binary, ROC AUC) |
| Held-out test rows | Covertype 20,000, Adult 12,000. Split off first, never seen by any search or selection, scored once |
| Search | 10,000 rows per dataset, stratified 2-fold cross-validation |
| Selection | The 5 best distinct configurations are re-scored with 5-fold CV; the best confirmed one is chosen |
| Refit | The chosen configuration is trained once on the train rows (Covertype 60,000, Adult 36,000) |
| Methods | EvoSynth, Random Search and Optuna TPE with 500 evaluations each and the same selection and refit; FLAML with the same wall time as EvoSynth; each model family with library defaults |
| Splits | The exact row indices are published in [EvoSynth-Bench on Zenodo](https://doi.org/10.5281/zenodo.23645119) |

### Held-out test scores

| Method | Covertype accuracy | Search time | Adult ROC AUC | Search time |
|---|---|---|---|---|
| Untuned XGBoost | 85.58 | – | 92.70 | – |
| Untuned LightGBM | 84.69 | – | 92.92 | – |
| Untuned RandomForest | 89.09 | – | 90.74 | – |
| Untuned ExtraTrees | 89.77 | – | 89.15 | – |
| FLAML | 92.53 | 13.0 min | **93.13** | 3.0 min |
| Random Search | **93.89** | 42.4 min | 92.98 | 19.1 min |
| Optuna TPE | 93.87 | 49.8 min | 92.95 | 3.3 min |
| **EvoSynth** | **93.89** | **12.2 min** | 92.96 | **3.0 min** |

- **EvoSynth is level with Random Search and Optuna** (within 0.03 points on both datasets) and selects the right model family for each: ExtraTrees with interaction features on Covertype, XGBoost on Adult.
- **Model choice matters most.** On Covertype the tuned searches are 4.1 points above the best untuned model; on Adult, where default boosting is already strong, only 0.03–0.06.
- **FLAML** is 1.4 points lower on Covertype and the best on Adult.
- **EvoSynth's shorter search time** comes from evaluating candidates in parallel (the baselines ran one trial at a time).
- **Why the tuned methods tie on Covertype:** the best configurations all build the same effective model during the search (forests are capped at 150 trees, and the same depth and number of features follow from the genes), so every good search reaches the same score.

### Optimizer ablation (Covertype, 500 evaluations each)

Each optimizer was also run alone with the full budget; all five runs were scored by the same [composite scoring](../concepts/composite-scoring.md) engine.

| Method | Best search CV at 125 evaluations | at 500 evaluations | Diversity at 500 |
|---|---|---|---|
| GA alone | 81.53 | 82.21 | 0.085 |
| PSO alone | 82.35 | 82.35 | 0.093 |
| DE alone | 82.13 | 82.34 | 0.363 |
| CMA-ES alone | 81.89 | 82.35 | 0.227 |
| **EvoSynth** | 82.08 | **82.35** | 0.206 |

EvoSynth matches the best single optimizer at the full budget without knowing in advance which one that is. The best single optimizer changes from run to run, which is the situation the [meta-optimizer](../concepts/meta-optimizer.md) is designed for.

### The meta-optimizer at work

From the Covertype run's log:
1. After 5 Tier 1 iterations, **DE** and **CMA-ES** were promoted. DE had a lower best score than CMA-ES but the highest composite score, because it was still improving and had the most diverse island.
2. At the first checkpoint **GA** displaced DE by a **SWAP** (UCB 0.592 against 0.369).
3. GA did not improve the global best within its 5-iteration grace period, so the swap was **rolled back**.
4. **CMA-ES** found the winning configuration: 82.35% search CV, 84.84% after 5-fold confirmation, 93.89% on the held-out test rows.

On Adult, GA and PSO were promoted, two swaps followed, and PSO found the winner.

### Speed-up

The same 40 Covertype configurations evaluated under four conditions on a 12-thread CPU (`evosynth speedup`):

| Condition | Time | Speed-up |
|---|---|---|
| Sequential | 255.6 s | 1.00× |
| Sequential + early stopping | 219.0 s | 1.17× |
| Parallel (12 threads) | 43.7 s | 5.85× |
| **Parallel + early stopping** | **41.9 s** | **6.10×** |

### Inference cost of the selected model

EvoSynth delivers one model, so serving costs whatever that model costs (single row, one thread):

| Selected model | Latency per row | Size |
|---|---|---|
| Covertype: ExtraTrees + interaction features | 12.5 ms | 470 MB |
| Adult: XGBoost | 0.26 ms | 0.4 MB |

### Neural architecture search

On Fashion-MNIST (160 evaluations, each CNN trained for 2 epochs on 10,000 images), EvoSynth reached **81.8%** validation accuracy with no changes to the engine.
