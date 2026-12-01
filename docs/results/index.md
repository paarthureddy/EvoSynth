# Results at a Glance

## The question

Can an online portfolio of evolutionary optimizers match the best single optimizer without knowing in advance which one that is, and does it pay off in accuracy, compute or time?

The project guide set the bar: a win on at least one of the three, not a neutral result.

## The answer

| Measure | Result | Evidence |
|---|---|---|
| **Accuracy** | **Tie with the best.** Statistically level with DE and PSO alone; significantly better than Optuna TPE, random search, GA alone and Nevergrad's NGOpt | [Surrogate Benchmark](/results/benchmark), 12 tasks × 5 seeds |
| **Total compute** | **Win against DE**, the best single optimizer: the cost-aware variant needs 0.77× DE's training compute at the same score (lower on 11 of 12 tasks, p = 0.002), and 0.73× on fresh seeds (10 of 12, p = 0.034). No consistent difference against PSO | [Surrogate Benchmark](/results/benchmark#compute), [Ablations and Replication](/results/ablations) |
| Compute to a target score | No significant difference | [Surrogate Benchmark](/results/benchmark#compute) |
| Evaluations to a target score | No win; mixed | [Surrogate Benchmark](/results/benchmark#evaluations-to-a-target) |
| Cost of the final model | Mixed: smaller and faster on Covertype, slower on Poker Hand, similar on Adult and HIGGS | [Real-Data Study](/results/real-data) |
| **Wall-clock time** | **No win.** With one evaluation thread each, EvoSynth's total search time is between Optuna's and random search's | [Real-Data Study](/results/real-data#search-time) |
| Real data | Within 0.12 points of the best other tuner on each of four datasets | [Real-Data Study](/results/real-data) |

**In one sentence:** EvoSynth reaches the accuracy of the best single optimizer (DE) with about a quarter less training compute, but it is not more accurate, not faster at equal parallelism, and it does not choose the best optimizer per task better than always running DE.

## What was run

| Study | Set-up | Runs |
|---|---|---|
| Surrogate benchmark | 12 YAHPO Gym tasks, seeds 0–4, 500 evaluations, 18 methods | 1,080 |
| Ablations | 20 one-factor changes of EvoSynth and 2 of random search, seeds 0–2, each paired with its default | 828 |
| Confirmation | The one promising ablation and the compute claim, re-tested on fresh seeds 5–9 under rules fixed before running | 360 |
| Real-data study | Covertype, Adult, Poker Hand, HIGGS; seed 42; 500 evaluations; the same refit and held-out test for every tuner | 30 |
| Noise calibration | 20 configurations × 5 splits per real dataset | — |

All runs, trajectories and tables are published as [EvoSynth-Bench v3.0.0](https://doi.org/10.5281/zenodo.24728489) ([Reproducing the Results](/results/reproduce)).

## How the numbers are compared

* **Per task first.** Compute varies by orders of magnitude between tasks, so every comparison is made task by task and then combined: mean ranks, win/tie/loss counts, geometric-mean ratios, and Wilcoxon signed-rank tests over the 12 tasks with Holm correction for multiple comparisons.
* **Claims found after looking are re-tested.** The compute claim and the most promising ablation were found by looking at the data, so both were re-run on fresh seeds with a decision rule written down before the runs. The compute claim held; the ablation did not.
* **Corrections are kept visible.** An earlier version of the results claimed 2.5–4× less compute to a target than DE; it came from medians pooled over all tasks and did not hold task by task. That and every other correction is listed in [Corrections and History](/results/history).

## Earlier results

The first run of the corrected system (v2: Covertype and Adult, one seed) is described on the [Real-Data Study](/results/real-data#the-v2-run) page. The numbers presented at the panel review (v1) are not comparable with any later results; why is explained in [Corrections and History](/results/history).
