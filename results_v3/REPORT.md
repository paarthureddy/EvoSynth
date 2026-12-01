# EvoSynth after the to-do list: results report

**Date:** 1 December 2026 (compute claims corrected the same evening, see the note below) · **Branch:** `todos` · **Plan:** `plans/todo-implementation-plan.md` (Phase 7)

**Question.** After implementing every to-do (N1–N10) and adding a shared-population variant, is EvoSynth better than the alternatives on at least one of four measures: accuracy, evaluations to target, compute or time to target, or final model cost?

## Bottom line

| Measure | Result | Evidence |
|---|---|---|
| Accuracy | **Tie** with the best single optimizer; significantly better than Optuna TPE, Random Search, GA and NGOpt | Benchmarks: 12 tasks × 5 seeds; real data: 4 datasets |
| Evaluations to target | **No win.** Mixed: some variants are faster to the target than DE, others are slower than PSO | Benchmarks |
| Compute to target | **No significant win.** Per task, EvoSynth needs 0.68–0.83× DE's compute to the easy target and 0.87–0.98× to the hard one, but no difference is significant, and PSO alone needs about the same | Benchmarks, expected running time per task |
| Total compute | **Win against DE, the best single optimizer: the cost-aware variant uses 0.77× DE's total compute at the same test score** (less on 11 of 12 tasks, p = 0.002; score −0.01 points, p = 0.62). **Replicated on fresh seeds 5–9:** 0.73× (10 of 12 tasks, p = 0.034), score −0.06 points (p = 0.11). Not against PSO alone (no consistent difference) | Benchmarks, two seed sets, decision rule fixed before the replication |
| Final model cost | **Mixed.** Smaller and faster on Covertype, slower on Poker Hand, similar on Adult and HIGGS | Real data |
| Wall-clock time | **No win.** With one evaluation thread for every method, EvoSynth is never the fastest: 2nd of 4 tuners on three datasets, 3rd on Covertype | Real data, 1-worker rerun |

So the result is not neutral, but the win is modest: cost-aware EvoSynth reaches the same accuracy as DE, the best single optimizer on average, with about a quarter less total compute, and this replicated on fresh seeds. It does not reach a higher accuracy, it is not faster to a target, and it is not cheaper than PSO alone.

> **Correction (1 December 2026, evening).** The first version of this report claimed "2.5–4× less compute to target than DE" and "15–29% less compute" for the cost-aware variant. Both came from figures pooled over all 12 tasks: medians over the runs that reached the target, and means of total compute. A few tasks with expensive models dominate pooled figures, and medians over successful runs ignore failed runs. Compared per task, with the expected running time (ERT) used by the COCO benchmarking platform, those claims do not hold. The figures in this version are per task: `summary/bench_compute.md` (seeds 0–4) and `confirm/summary/bench_compute.md` (seeds 5–9).

## What was run

| Study | Set-up | Runs |
|---|---|---|
| Main benchmark study | 12 YAHPO surrogate tasks (6 `rbv2_super` with 39 dimensions, 3 `xgboost` with 15, 3 `ranger` with 9), 5 seeds, 500 evaluations, noise σ = 0.36 points; 18 methods | 1080 |
| Ablations | 20 one-factor changes of EvoSynth and 2 of Random Search, seeds 0–2, each paired with its own default | 828 |
| Confirmation | The one promising ablation, re-tested on fresh seeds 5–9 with a decision rule fixed in advance (`plans/paper-notes.md`) | 240 |
| Compute replication | DE and PSO alone on the same fresh seeds 5–9, to re-test the compute claim against them with a decision rule fixed in advance | 120 |
| Real case study | Covertype, Adult, Poker Hand, HIGGS; seed 42; 10,000 search rows; 500 evaluations; the same retraining on held-out test rows for every tuner | 33 |

**Methods in the benchmark study:**
- EvoSynth in four variants: default islands, shared population, rank-normalised reward, and cost-aware reward.
- Each of its optimizers alone: GA, PSO, DE, CMA-ES.
- Nevergrad's NGOpt, DE, PSO and CMA, each with typed and array parametrization.
- Optuna TPE and Random Search.

**The scores:**
- Benchmark score: the noise-free test score of the configuration each method selected.
- Compute: the surrogate's reported training time, summed over evaluations.

## 1. Accuracy

**Benchmarks.** The Friedman test shows the methods differ (p = 1.9 × 10⁻¹⁶). Nemenyi critical difference: 7.6 rank units.

| Method | Mean rank | Mean test | EvoSynth default win/tie/loss | Holm p |
|---|---|---|---|---|
| DE alone | 3.83 | 90.73 | 2/1/9 | 0.24 |
| EvoSynth shared | 4.83 | 90.63 | | |
| EvoSynth rank | 4.92 | 90.42 | | |
| EvoSynth cost-aware | 5.17 | 90.72 | | |
| PSO alone | 5.25 | 90.93 | 5/1/6 | 0.76 |
| EvoSynth default | 5.75 | 90.35 | | |
| Optuna TPE | 10.75 | 89.50 | 11/0/1 | **0.021** |
| GA alone | 11.50 | 89.23 | 11/0/1 | **0.038** |
| Random Search | 12.92 | 88.35 | 11/1/0 | **0.017** |
| NGOpt (typed) | 14.92 | 87.90 | 11/1/0 | **0.017** |

- EvoSynth is statistically level with DE and PSO alone.
- It is significantly better than Optuna, GA, Random Search and NGOpt.
- On a single task it does not beat the best single optimizer for that task.

**Real data (held-out test score, seed 42).**

| Dataset | Best EvoSynth variant | Best other tuner | Best overall |
|---|---|---|---|
| Covertype (accuracy) | 93.89 | NGOpt 93.95 | NGOpt 93.95 |
| Adult (ROC AUC) | 93.06 (no feature engineering) | Random Search 92.98 | FLAML 93.13 |
| Poker Hand (accuracy) | 99.31 (cost-aware) | Optuna 99.43 | Optuna 99.43 |
| HIGGS (ROC AUC) | 79.93 (no feature engineering) | Random Search 79.72 | FLAML 80.87 |

- EvoSynth is within 0.12 points of the best other tuner on every dataset, and it is the best tuner on Adult and HIGGS.
- On HIGGS, FLAML and untuned LightGBM (80.16) beat every tuner. With only 10,000 search rows, tuning on HIGGS overfits.
- Feature engineering matters: without it, Covertype falls 1.3 points and Poker Hand falls 30.

## 2. Evaluations to target

**Targets.** The easy target is Random Search's mean final score on the task. The hard target is the median, over all methods, of the mean final score. Each median is taken over the runs that reached the target; the count of runs reaching the hard target is in the last column.

| Method | Easy target (median evaluations) | Hard target (median evaluations) | Runs reaching hard target |
|---|---|---|---|
| DE alone | 134 | 240 | 50/60 |
| PSO alone | 67 | 102 | 44/60 |
| EvoSynth shared | 91 | **163** | 44/60 |
| EvoSynth default | 102 | 258 | 48/60 |
| EvoSynth cost-aware | 114 | 243 | 46/60 |
| Optuna TPE | 49 | 97 | 32/60 |

- No clear win.
- The shared-population variant reaches the hard target in fewer evaluations than DE.
- PSO and Optuna reach the target sooner, but in fewer runs.

## 3. Compute to target and total compute

Every figure here is computed per task and then combined over the 12 tasks:
- **Ratio:** EvoSynth ÷ the other method, per task; the geometric mean over tasks. Below 1 means EvoSynth needs less.
- **Tasks:** on how many tasks EvoSynth needs less / more.
- **p:** Wilcoxon signed-rank test over the tasks on the log ratios.
- **ERT** (expected running time): the compute spent by all seeds until the target, counting a run that never reaches it with its whole budget, divided by the number of seeds that reached it.

**Total compute per run, cost-aware EvoSynth against the single optimizers.** On seeds 5–9 the decision rule was fixed before DE and PSO were run (`../plans/paper-notes.md`).

| Against | Seeds 0–4: compute ratio (tasks, p) | Seeds 0–4: test score difference (p) | Seeds 5–9: compute ratio (tasks, p) | Seeds 5–9: test score difference (p) |
|---|---|---|---|---|
| **DE alone** | **0.77** (11/1, 0.002) | −0.01 (0.62) | **0.73** (10/2, 0.034) | −0.06 (0.11) |
| PSO alone | 0.76 (8/4, 0.18) | −0.20 (0.62) | 1.30 (3/9, 0.11) | +0.46 (0.38) |
| EvoSynth default | 0.99 (6/6, 0.85) | +0.37 (0.20) | 0.84 (8/4, 0.034) | −0.32 (0.064) |

- **Against DE the saving holds on both seed sets** at the same test score: the decision rule's two conditions (compute significantly lower; score difference not significant and within ±0.2 points) are both met on the fresh seeds. DE wins on more tasks by small margins (8 of 12 on seeds 5–9), so "same accuracy" means no significant or practically relevant difference, not a tie on every task.
- **Against PSO there is no consistent difference**: EvoSynth used less compute on seeds 0–4 and more on seeds 5–9.
- **The saving comes mostly from the portfolio, not from the cost-aware reward.** The default EvoSynth also uses 0.78× DE's compute on seeds 0–4 (10/2, p = 0.007), and the cost-aware reward saves compute against the default only on seeds 5–9.

**Compute to target (ERT, seeds 0–4).**

| Against | Easy target | Hard target |
|---|---|---|
| DE alone | 0.68 (8/4) | 0.87 (7/5) |
| PSO alone | 0.91 (5/7) | 0.95 (6/6) |
| Optuna TPE | 0.62 (5/7) | 0.49 (6/6) |

None of these is significant after Holm correction, so EvoSynth is **not** shown to reach a target with less compute. (Cost-aware variant shown; the other variants are similar: `summary/bench_compute.md`.)

## 4. Final model cost (real data)

| Dataset | EvoSynth best (ms per row / MB) | Optuna | Random Search |
|---|---|---|---|
| Covertype | shared 9.6 / 361 | 10.4 / 456 | 16.7 / 702 |
| Adult | 0.27 / 0.4 | 0.27 / 0.3 | 0.92 / 2.2 |
| Poker Hand | 1.09–1.77 / 3.6–4.1 | 0.91 / 4.7 | 0.56 / 2.7 |
| HIGGS | 0.45 / 1.1 | 0.44 / 0.9 | 0.46 / 1.5 |

- On Covertype, the shared variant gives the smallest and fastest of the tuned models.
- On Poker Hand, EvoSynth's models are slower per row.
- On Adult and HIGGS, they are similar.

## 5. Other findings

- **Overtuning** (the selected configuration's test score falling below the best configuration evaluated): the shared population has the lowest, 0.051 points against DE's 0.087 and the default's 0.102. It also has the best anytime curve from about 150 to 450 evaluations.
- **Ablations:** none of the 20 EvoSynth changes is significant after Holm correction; all lie within ±0.43 points. The most promising, a random tier split (+0.35, 9/0/3), was **rejected** on fresh seeds (−0.52, 5/0/7, p = 0.27). The default weights and constants therefore stay.
- **Confirm-before-select:** selecting the raw best by search score instead hurts Random Search significantly (Holm p = 0.020, 0/4/8). The confirmation step earns its place.
- **Bug found and fixed:** on Poker Hand, LightGBM's default `min_child_weight` (0.001) let the extremely rare classes (1 and 14 training rows) drive leaf values to extremes. Early stopping then halted at 12–35 trees, and near-identical configurations scored anywhere from 69 to 99. The new setting `evaluation.lgbm_min_child_weight = 0.1` fixed it: every LightGBM configuration then scores 99.2–99.3. The Poker Hand runs were redone; the earlier runs are kept in `superseded/`. The Adult and HIGGS results did not change.
- **v2 → v3 on Covertype and Adult:** EvoSynth selects the same configuration with the same test score (93.89 and 92.96). The new defaults do not change existing results (`comparison/`).

## Limitations

- **Wall-clock time, measured fairly, is not a win.** EvoSynth first evaluated with 8 parallel threads and the baselines with 1, which made its raw times look 2–4× shorter. Rerun with one evaluation thread (`results_v3/search/*/cost_seq/`), its search time (s) and test score (%) are:

  | Dataset | EvoSynth, 1 worker | Optuna TPE | Random Search | NGOpt |
  |---|---|---|---|---|
  | Covertype | 2,936 / 93.85 | 2,987 / 93.87 | **2,547** / 93.89 | 2,929 / 93.95 |
  | Adult | 383 / 92.96 | **195** / 92.95 | 1,145 / 92.98 | 829 / 92.93 |
  | Poker Hand | 2,183 / 99.22 | 3,077 / 99.43 | 2,310 / 99.30 | **1,540** / 99.27 |
  | HIGGS | 1,999 / 79.66 | **495** / 79.34 | 2,492 / 79.72 | 2,241 / 79.59 |
  | Total | 7,502 | **6,754** | 8,494 | 7,540 |

  EvoSynth is 2nd of 4 on three datasets and 3rd on Covertype. Parallel evaluation is an engineering speed-up that the other tuners could also use.
- **Rewards that use measured time make runs machine-dependent.** The 1-worker runs chose a different model than the 8-thread runs on Covertype, Poker Hand and HIGGS (test scores 0.05–0.11 points apart), because the cost-aware reward divides by the measured evaluation time. A machine-independent cost signal, such as a predicted training cost, would fix this.
- **The real case study uses one seed.** Differences under about 0.2 points between tuners are within run-to-run variation.
- **The benchmarks are surrogates.** Scores and costs come from YAHPO models of real training runs, with added noise.

## Files

| What | Where |
|---|---|
| Benchmark tables, statistical tests, CD diagram, anytime curves, compute per task | `summary/bench_table.md`, `bench_compute.md`, `bench_tests.md`, `bench_cd.png`, `bench_anytime.png`, `bench_per_task.md` |
| Real-data table | `summary/main_table.md` |
| Ablations, paired with their defaults | `ablation/summary/bench_ablation.md` |
| Confirmation run | `confirm/summary/bench_ablation.md` |
| Before/after against v2 | `comparison/comparison.md`, `comparison/ranking.md` |
| Pre-registered decision rules | `../plans/paper-notes.md` |
