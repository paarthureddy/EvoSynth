# Surrogate Benchmark

The main evidence: 12 tasks, 5 seeds, 18 methods, 1,080 runs.

## Set-up

| Item | Setting |
|---|---|
| Tasks | 12 classification tasks from YAHPO Gym: 6 `rbv2_super` (39 dimensions, six learners), 3 `rbv2_xgboost` (15), 3 `rbv2_ranger` (9) |
| Scores | The surrogate's prediction is the **test score**; methods search on the **search score**, the test score plus Gaussian noise of 0.36 points, the level measured on the real datasets ([Evaluation and Datasets](/concepts/evaluation#the-surrogate-benchmark)) |
| Compute | Each evaluation's predicted training time |
| Budget | 500 evaluations per run, then the same confirm-before-select for every method |
| Seeds | 0–4 |
| Methods | EvoSynth in four variants (default islands, shared population, rank normalisation, cost-aware reward); GA, PSO, DE and CMA-ES alone; Nevergrad NGOpt, DE, PSO and CMA, each typed and array; Optuna TPE; random search |
| Statistics | Mean ranks; Friedman test and Nemenyi critical difference; Wilcoxon signed-rank over the 12 tasks with Holm correction; compute as per-task ratios |

## Accuracy

The Friedman test shows the methods differ (p = 1.9 × 10<sup>−16</sup>). Mean rank over the 12 tasks (1 = best), mean noise-free test score of the selected configuration, and the win/tie/loss and Holm-corrected Wilcoxon p of EvoSynth (cost-aware) against each method (tie = within 0.05 points):

| Method | Mean rank | Mean test | W/T/L | Holm p |
|---|---|---|---|---|
| DE alone | 3.83 | 90.73 | 3/2/7 | 1.00 |
| EvoSynth, shared population | 4.83 | 90.63 | 5/1/6 | 1.00 |
| EvoSynth, rank normalisation | 4.92 | 90.42 | 6/2/4 | 1.00 |
| **EvoSynth, cost-aware** | **5.17** | **90.72** | – | – |
| PSO alone | 5.25 | 90.93 | 5/1/6 | 1.00 |
| EvoSynth, default | 5.75 | 90.35 | 7/2/3 | 1.00 |
| CMA-ES alone | 7.50 | 89.95 | 7/3/2 | 0.55 |
| Nevergrad CMA | 8.33 | 89.81 | 8/2/2 | 0.10 |
| Nevergrad DE | 8.50 | 89.68 | 8/2/2 | 0.19 |
| Optuna TPE | 10.75 | 89.50 | 10/1/1 | **0.029** |
| GA alone | 11.50 | 89.23 | 10/1/1 | **0.029** |
| Random search | 12.92 | 88.35 | 10/2/0 | **0.021** |
| Nevergrad NGOpt | 14.92 | 87.90 | 11/1/0 | **0.008** |

(Nevergrad's array-parametrized variants and its PSO rank between 9.7 and 14.8; all are significantly below the cost-aware variant except array DE. Full table: `summary/bench_table.md` in the release.)

![Critical-difference diagram of the 18 methods](/bench_cd.png)

*Critical-difference diagram: methods joined by a bar are not significantly different (Nemenyi, critical difference 7.6 rank units).*

**Reading.** EvoSynth is level with the best single optimizers and significantly better than the standard tuners. It does **not** pick the best optimizer per task: among the four optimizers alone, PSO was best on 6 tasks, DE on 5 and GA on 1, and on 11 of the 12 tasks the cost-aware variant scores below the best of them.

### Per task

Seed-mean test score of the selected configuration:

| Task | EvoSynth (cost-aware) | DE alone | PSO alone | Optuna TPE | Random search | Best of all 18 |
|---|---|---|---|---|---|---|
| ranger_31 | 77.18 | **77.38** | 76.51 | 76.67 | 75.83 | DE alone |
| ranger_334 | 98.67 | **98.86** | 98.28 | 98.43 | 95.49 | DE alone |
| ranger_41027 | 87.27 | 87.42 | **87.73** | 86.81 | 86.62 | PSO alone |
| super_14 | 90.45 | 90.62 | 90.06 | 90.57 | 89.64 | Nevergrad CMA (array), 91.31 |
| super_1475 | 74.73 | 73.98 | **77.28** | 70.55 | 67.00 | PSO alone |
| super_1501 | 96.72 | 96.51 | **96.89** | 96.33 | 96.69 | PSO alone |
| super_300 | 98.13 | 98.19 | 98.33 | 98.16 | 98.17 | EvoSynth (rank), 98.35 |
| super_375 | 98.08 | 98.32 | 97.79 | 97.63 | 97.77 | EvoSynth (shared), 98.50 |
| super_40975 | **98.89** | 98.86 | 98.69 | 98.47 | 98.80 | EvoSynth (default), 98.89 |
| xgboost_1480 | 77.23 | 77.21 | 77.77 | 75.83 | 75.47 | EvoSynth (shared), 77.80 |
| xgboost_40978 | 98.51 | **99.30** | 98.51 | 97.26 | 95.57 | DE alone |
| xgboost_40982 | 92.80 | 92.12 | **93.27** | 87.25 | 83.17 | PSO alone |

## Compute {#compute}

Every figure is computed per task and then combined over the 12 tasks:

* **Ratio:** EvoSynth ÷ the other method, per task; the geometric mean over tasks. Below 1 means EvoSynth needs less.
* **Tasks:** on how many tasks EvoSynth needs less / more.
* **p:** Wilcoxon signed-rank test over the tasks on the log ratios.

### Total compute per run

Cost-aware EvoSynth against the single optimizers. On seeds 5–9 the decision rule was fixed before DE and PSO were run ([Ablations and Replication](/results/ablations#the-compute-replication)).

| Against | Seeds 0–4: ratio (tasks, p) | Score difference (p) | Seeds 5–9: ratio (tasks, p) | Score difference (p) |
|---|---|---|---|---|
| **DE alone** | **0.77** (11/1, 0.002) | −0.01 (0.62) | **0.73** (10/2, 0.034) | −0.06 (0.11) |
| PSO alone | 0.76 (8/4, 0.18) | −0.20 (0.62) | 1.30 (3/9, 0.11) | +0.46 (0.38) |
| EvoSynth, default | 0.99 (6/6, 0.85) | +0.37 (0.20) | 0.84 (8/4, 0.034) | −0.32 (0.064) |

* **Against DE the saving holds on both seed sets** at the same score: both conditions of the pre-registered rule (compute significantly lower; score difference not significant and within ±0.2 points) are met on the fresh seeds. The p-values are the pre-registered primary tests; corrected for all 17 comparisons in the full table, the seeds 0–4 result is p = 0.023.
* **Against PSO there is no consistent difference:** less compute on seeds 0–4, more on seeds 5–9.
* **The saving comes mostly from the portfolio, not from the cost-aware reward:** the default variant also needs 0.78× DE's compute on seeds 0–4 (10/2, p = 0.007).

### Compute to a target

**Targets.** The easy target is random search's mean final score on the task; the hard target is the median, over all methods, of their mean final scores. **ERT** (expected running time, from the COCO benchmarking platform) is the compute spent by all seeds until the target, counting a run that never reaches it with its whole budget, divided by the number of seeds that reached it.

| Against | Easy target: ERT ratio (tasks) | Hard target: ERT ratio (tasks) |
|---|---|---|
| DE alone | 0.68 (8/4) | 0.87 (7/5) |
| PSO alone | 0.91 (5/7) | 0.95 (6/6) |
| Optuna TPE | 0.62 (5/7) | 0.49 (6/6) |

None is significant after Holm correction, so EvoSynth is **not** shown to reach a target with less compute.

## Evaluations to a target {#evaluations-to-a-target}

Median evaluations to reach the target, over the runs that reached it:

| Method | Easy target | Hard target | Runs reaching the hard target |
|---|---|---|---|
| DE alone | 134 | 240 | 50/60 |
| PSO alone | 67 | 102 | 44/60 |
| EvoSynth, shared | 91 | **163** | 44/60 |
| EvoSynth, default | 102 | 258 | 48/60 |
| EvoSynth, cost-aware | 114 | 243 | 46/60 |
| Optuna TPE | 49 | 97 | 32/60 |

No clear win. The shared variant reaches the hard target in fewer evaluations than DE; PSO and Optuna reach targets sooner but in fewer runs.

## Anytime performance

![Normalised incumbent score against evaluations for every method](/bench_anytime.png)

*The best score found so far, normalised per task and averaged over tasks and seeds. The shared variant has the best curve from about 150 to 450 evaluations, but the difference is not significant.*

## Overtuning

The selected configuration's true score falls short of the best configuration evaluated by 0.05–0.13 points on average for every method. The shared variant has the lowest (0.051), not significantly. See [Selection and Final Model](/concepts/selection#overtuning-measured).

## Limitations of this study

The scores and costs are surrogate predictions, and 12 tasks give the tests limited power. See [Limitations](/results/limitations).
