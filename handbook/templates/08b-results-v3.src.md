# 08b — Results (v3)

This chapter reports the **v3 results**: every experiment run after the improvements agreed at the review of 30 November 2026 were implemented ([01](01-overview.md) § 5). It is organised so that the results come first:

- **Sections 1–4** are the results: one verdict table, then the three full result tables.
- **Section 5** explains, step by step, how those results were produced.
- **Section 6** lists the limitations.

Every number is generated from the `result.json` files under `results_v3/` (and, for runs reused from v2, under `results/`); none is typed by hand. The short written report is [`results_v3/REPORT.md`](../results_v3/REPORT.md); the plan is `plans/todo-implementation-plan.md`. Chapter [08](08-results.md) describes the v2 run, which is the "before" side of the comparison.

> **The question set at the review of 30 November 2026.** After implementing every agreed improvement, is EvoSynth better than the alternatives on at least one measure: accuracy, evaluations to a target, compute or time to a target, or the cost of the final model? A neutral result does not count.

---

## 1. The answer in one table

| Measure | What is measured, in what unit | Verdict | Evidence |
|---|---|---|---|
| **Accuracy** | Test accuracy (%) of the configuration each method finally selects; ranks over 12 tasks; held-out test score (%) on real data | **Tie with the best.** Statistically level with DE and PSO alone (Holm p ≥ 0.24); significantly better than Optuna TPE, Random Search, GA and NGOpt (Holm p 0.017–0.038) | Tables A1, A3, B |
| **Evaluations to target** | Number of evaluations until the incumbent reaches the target score | **No win.** Mixed: the shared variant needs fewer than DE for the hard target (163 vs 240), but PSO and Optuna need fewer than any EvoSynth variant | Table A2 |
| **Compute to target** | Expected running time (ERT): training seconds (YAHPO-predicted) spent per run that reaches the target, compared task by task; independent of parallel threads | **No significant win.** Per task, EvoSynth needs 0.68–0.83× DE's compute to the easy target and 0.87–0.98× to the hard one, but no difference is significant, and PSO alone needs about the same | Table A4 |
| **Total compute** | Training seconds summed over the whole 500-evaluation run, compared task by task | **Win against DE, the best single optimizer.** The cost-aware variant uses 0.77× DE's compute at the same score (seeds 0–4: less on 11 of 12 tasks, p = 0.002; score −0.01 points, p = 0.62), **replicated on fresh seeds 5–9** (0.73×, 10 of 12 tasks, p = 0.034; score −0.06 points, p = 0.11). No consistent difference against PSO alone | Table A4 |
| **Final model cost** | Prediction latency (ms per row, one thread) and pickled model size (MB) of the delivered model | **Mixed.** Smallest and fastest tuned model on Covertype; slower on Poker Hand; similar on Adult and HIGGS | Table B |
| **Wall-clock time** | Seconds of search on real data, with one evaluation thread for every method | **No win.** EvoSynth is never the fastest: 2nd of 4 tuners on three datasets and 3rd on Covertype. Over the four datasets its total is level with NGOpt, above Optuna and below Random Search. Its shorter times in the earlier runs came from evaluating 8 candidates in parallel | § 5, step 13 |

**In one sentence:** cost-aware EvoSynth reaches the same accuracy as DE, the best single optimizer on average, with about a quarter less total training compute, and this held on fresh seeds; it does not reach a higher accuracy, is not faster to a target, and is not cheaper than PSO alone.

> **Correction (1 December 2026, evening).** The first version of this chapter claimed "2.5–4× less compute to target than DE" and a "15–29%" saving for the cost-aware variant. Both came from figures pooled over all 12 tasks, which a few tasks with expensive models dominate; the medians also left out runs that never reached the target. Compared task by task (Table A4), those claims do not hold. The claims in this version are per task.

---

## 2. Table A — Surrogate benchmark: 12 tasks × 5 seeds × 18 methods

### How to read Table A

- **The score is classification accuracy in %.** It is the YAHPO surrogate's prediction for the configuration each method **finally selects**, without noise, so it plays the role of a held-out test score. During the search, methods see only a noisy version of it (§ 5, step 3).
- **One number per method per task:** the score is first averaged over the 5 seeds of each task. These task-level means are then combined over the 12 tasks.
- **Budget:** every method gets 500 evaluations. After the search, every method selects its final configuration the same way: the 5 best are re-scored with 5-fold noise and the best re-scored one is kept.

↑ means higher is better; ↓ means lower is better. EvoSynth rows are in bold.

### Table A1 — Accuracy and statistical tests

| Column | Meaning | Unit and direction |
|---|---|---|
| Mean rank | The method's rank on each task (1 = best of the 18; ties share the average rank), averaged over the 12 tasks | 1–18, ↓ |
| Test acc. | Seed-mean selected test accuracy, averaged over the 12 tasks | %, ↑ |
| Normalised | Per task, (score − worst method) / (best method − worst method), averaged over tasks | 0–1, ↑ |
| Overtuning | Best test score among the run's incumbents minus the test score of its final incumbent: how much the search "overfitted" the noisy validation score | accuracy points, ↓ |
| W/T/L, Holm p | Over the 12 tasks: tasks where EvoSynth default wins / ties (within 0.05 points) / loses against this method; Wilcoxon signed-rank test over the 12 task means, Holm-corrected. For the EvoSynth variants, it is the default against that variant | p < 0.05 in bold |
| vs best single optimizer per task | Per task, the method against the best of GA, PSO, DE and CMA-ES alone on that task (an oracle that knows the best optimizer in advance) | W/T/L over 12 tasks |

<!-- TABLE A -->

### Table A2 — Evaluations and compute to reach a target score

| Column | Meaning | Unit and direction |
|---|---|---|
| Easy target | Per task: Random Search's mean final score | % accuracy |
| Hard target | Per task: the median, over all 18 methods, of their mean final scores (a level about half the methods do not reach on average) | % accuracy |
| Runs reached | Of the 60 runs (12 tasks × 5 seeds), how many reached the target within 500 evaluations | count, ↑ |
| Evaluations | Median number of evaluations until the incumbent first reached the target (over the runs that reached it) | evaluations, ↓ |
| Compute | Median training seconds (YAHPO-predicted), summed over all evaluations until the target was reached. Independent of parallel threads | seconds, ↓ |
| Total compute per run | Training seconds summed over all 500 evaluations (12 h ≈ 43,000 s) | seconds, ↓ |

Rows are in the same order as Table A1. In bold: the lowest value of each column among methods that reached that target in at least 30 of 60 runs. A method that rarely reaches the target can show a low median only because it reached it on easy tasks.

> **Descriptive only.** The medians and totals in Table A2 pool all 12 tasks, whose compute differs by orders of magnitude, so a few expensive tasks dominate them. Methods are compared task by task in Table A4.

<!-- TABLE AS -->

**Statistical tests over all 18 methods.**
- Friedman test: χ² = 114.3, p = 1.9 × 10⁻¹⁶, so the methods are not all equal.
- Nemenyi critical difference: **CD = 7.6 rank units** at α = 0.05. Two methods whose mean ranks differ by less than 7.6 are not significantly different by this test. It is conservative with 18 methods and 12 tasks: DE (3.83) cannot be separated from anything ranked up to 11.4, Optuna TPE (10.75) included.
- The pairwise Wilcoxon tests in Table A1 are more powerful. They do separate EvoSynth from Optuna TPE, GA, Random Search and NGOpt (Holm p < 0.05).

**Gap closed.**
- Of the four isolated optimizers, DE is the single best (mean normalised score 0.906). Picking the best of the four per task, which needs an oracle, would give 0.980.
- Every EvoSynth variant scores below DE on this measure, so its gap closed is negative: from −0.28 for cost-aware to −0.74 for the default. EvoSynth does **not** yet pick the right optimizer per task better than simply always using DE.

### Table A4 — Compute and score compared task by task

Each row compares one EvoSynth variant with one other method over the 12 tasks, on the main seeds (0–4) and on the fresh seeds (5–9), where only DE, PSO and EvoSynth ran.

| Column | Meaning | Unit and direction |
|---|---|---|
| Total compute: ratio | Per task, EvoSynth's mean total compute per run ÷ the other method's; the geometric mean over the 12 tasks. In bold if p < 0.05 | ratio, ↓ (below 1 = EvoSynth uses less) |
| Tasks less / more | Tasks on which EvoSynth used less / more total compute | count |
| p, p (Holm) | Wilcoxon signed-rank test over the tasks on the log ratios; Holm-corrected over all the methods EvoSynth is compared with | probability |
| ERT easy / hard: ratio | The same ratio for the expected running time to the easy and hard targets: compute spent by all seeds until the target, a run that never reaches it counting with its whole budget, divided by the number of seeds that reached it. On seeds 5–9 there is no Random Search run, so both targets are the median method's score | ratio, ↓ |
| Score difference | Mean over tasks of EvoSynth's selected test score minus the other method's | points, ↑ |
| Score W/T/L, p | EvoSynth's wins / ties / losses in score over the tasks (tie within 0.05 points); Wilcoxon over the tasks, not corrected | count; probability |

<!-- TABLE K -->

**What Table A4 shows.**
- **Against DE, cost-aware EvoSynth uses about a quarter less total compute at the same score, on both seed sets.** On the fresh seeds this was tested with a decision rule written down before DE and PSO were run (step 9b). DE wins more tasks by small margins, so "same score" means no significant or practically relevant difference (under 0.2 points), not a tie on every task.
- **Against PSO alone there is no consistent difference:** EvoSynth used less compute on seeds 0–4 and more on seeds 5–9.
- **The saving comes mostly from the portfolio, not from the cost-aware reward.** The default EvoSynth also used 0.78× DE's compute on seeds 0–4, and the cost-aware reward saved compute against the default only on seeds 5–9.
- **Reaching a target (ERT) is not significantly cheaper** for EvoSynth than for DE, PSO or Optuna TPE.

![Critical-difference diagram: methods joined by a bar are not significantly different](../results_v3/summary/bench_cd.png)

![Anytime curves: normalised incumbent test score against evaluations (median and inter-quartile range over 60 task × seed runs)](../results_v3/summary/bench_anytime.png)

### Table A3 — Per task

- Each cell is the seed-mean selected test accuracy (%), with the standard deviation over the 5 seeds underneath.
- In bold: the best of all 18 methods on that task, which may be a method not shown here; the last column names it.
- Under each task name is the size of its search space:
  - `super` tasks: rbv2_super, 39 dimensions, 6 learners with conditional hyperparameters;
  - `xgboost` tasks: 15 dimensions;
  - `ranger` tasks: 9 dimensions.
- The number in each task name is its OpenML dataset id.
- "Evo" = EvoSynth.

<!-- TABLE A2 -->

---

## 3. Table B — Real datasets (seed 42, 500 evaluations)

### How to read Table B

- **The score is the held-out test score in %.**
  - Covertype and Poker Hand use **accuracy**.
  - Adult and HIGGS use **ROC AUC** × 100.
  - Test rows are split off before anything else, and no search or selection ever sees them.
  - Each method's selected configuration is retrained once on the training rows, then scored once on the test rows.
| Column | Meaning | Unit and direction |
|---|---|---|
| Test | Held-out test score of the retrained selected configuration | %, ↑ |
| CV | 2-fold cross-validation score of the selected configuration on the 10,000 search rows: the score the search optimised. FLAML and the untuned models do not have one | % |
| Selected model | Model family chosen, plus the feature-engineering strategy if any (`interactions`: pairwise products of the top features) | — |
| Search time | Real elapsed time of the search. EvoSynth's 8-thread rows are **not comparable** with Random Search, Optuna and NGOpt, which use 1 thread; compare the "EvoSynth cost-aware, 1 worker" row instead (§ 5, step 13). FLAML was given a time budget equal to EvoSynth's 8-thread search time | seconds, ↓ |
| Threads | Candidates evaluated at the same time during the search | count |
| ms / row | Single-row prediction latency of the final model, on one thread | milliseconds, ↓ |
| MB | Size of the pickled final model | megabytes, ↓ |

- EvoSynth rows are in bold, and so is the best test score per dataset.
- **†** marks Covertype and Adult runs reused from the v2 run (same seed, rows, budget and retraining). Reusing them is valid because EvoSynth v3 reproduces v2 exactly there: same configuration, same test score.

<!-- TABLE B -->

**Datasets.**

| Dataset | Classes | Metric | Training rows (retraining) | Test rows | Search rows |
|---|---|---|---|---|---|
| Covertype | 7 | accuracy | 60,000 | 20,000 | 10,000 |
| Adult | 2 | ROC AUC | 36,000 | 12,000 | 10,000 |
| Poker Hand | 10 (two with 1 and 14 training rows) | accuracy | 60,000 | 20,000 | 10,000 |
| HIGGS | 2 | ROC AUC | 60,000 | 20,000 | 10,000 |

**Reading the table.**
- EvoSynth is within 0.12 points of the best other tuner on every dataset, and it is the best tuner on Adult and HIGGS. With one seed, differences under about 0.2 points are within run-to-run noise.
- On HIGGS, FLAML and untuned LightGBM beat every tuner: tuning on 10,000 rows overfits there.
- Feature engineering (interaction features) is essential on Poker Hand (99.3 vs 69.3) and helps on Covertype (93.9 vs 92.6).

---

## 4. Table C — Ablations and the confirmation run

Each row compares one change against the same method's own default, paired on the same tasks and seeds.
- **Accuracy change:** mean change in selected test accuracy, in points (> 0 means the change helps).
- **W/T/L:** over the 12 tasks.
- **Holm p:** Wilcoxon over the 12 tasks, Holm-corrected over all the changes of the same study.
- **Overtuning change:** < 0 means less overtuning.
- **Total compute, pooled:** change of the total compute summed over all tasks, in %. A few expensive tasks dominate it.
- **Total compute per task:** the geometric-mean ratio over the tasks (below 1 = the change saves compute), the tasks where it is cheaper / dearer, and the Wilcoxon p. Use this column, not the pooled one.

<!-- TABLE C -->

**What Table C shows.**
- **No change is significant** among the 20 EvoSynth ablations (all within ±0.43 points), so the default weights and constants stay.
- The most promising change, the random tier split (+0.35, 9/0/3), was re-tested on fresh seeds under a decision rule fixed in advance. It came out at −0.52 (5/0/7) and was **rejected**.
- The only significant result is that **raw selection hurts Random Search** (Holm p = 0.020). Confirm-before-select earns its place.
- `c_0.03` gives runs identical to the default: the bandit's choices do not change at that exploration level.

---

## 5. How these results were produced, step by step

### Step 1 — Freeze the v2 results and open a new results folder
- `results/` holds the v2 run, published on Zenodo v2.1.0. It was frozen: a marker file `results/FROZEN.md`, and the code refuses to write there.
- Every new run goes to `results_v3/`, with the same layout: `<experiment>/<dataset>/<variant>/seed_<k>/`. Each run has a `manifest.json` recording the full settings, so every number can be traced to the settings that produced it.
- A new command, `evosynth compare`, builds the before/after tables.

### Step 2 — Feasibility and noise calibration
- Installed Nevergrad 1.0.12 and YAHPO Gym 1.0.2 in a separate environment (`.venv`), and downloaded the YAHPO surrogate data for `rbv2_super`, `rbv2_xgboost` and `rbv2_ranger`. One surrogate evaluation takes 1.6–3 ms, so thousands of runs are affordable.
- **Noise calibration** (`tools/calibrate_noise.py`). A benchmark must be as noisy as a real search, or overtuning cannot appear.
  - On each real dataset, 20 random configurations were each scored with 2-fold CV on 5 different random splits.
  - The spread of a configuration's score across splits measures CV noise: Covertype 0.45, Adult 0.14, Poker Hand 0.62, HIGGS 0.24 points.
  - Their mean, **σ = 0.36 points**, is the noise used on every benchmark task.
  - File: `results_v3/calibration/noise_sigma.json`.

### Step 3 — The surrogate benchmark
- **What one evaluation does:**
  1. The optimizer proposes a vector in [0,1]^d.
  2. The vector is decoded into a configuration with the same decoding EvoSynth uses on real data, including conditional hyperparameters.
  3. YAHPO predicts the accuracy and the training time that configuration would have on the OpenML dataset.
- **What the search sees** is the accuracy plus Gaussian noise with σ = 0.36. The noise is seeded by configuration, so re-evaluating the same configuration gives the same value. Confirmation with 5 folds uses σ·√(2/5).
- **What is reported** is the noise-free accuracy. This makes overtuning measurable: the difference between what the search believed and what is true.
- **Tasks.**
  - 6 from `rbv2_super`: 39 dimensions; 6 learners (k-NN, glmnet, random forest, decision tree, SVM, XGBoost) with conditional hyperparameters.
  - 3 from `rbv2_xgboost`: 15 dimensions.
  - 3 from `rbv2_ranger`: 9 dimensions.
  - The OpenML ids were drawn at random with fixed seeds, not hand-picked.
- **Task screening** (`tools/screen_tasks.py`).
  - Each task was sampled with 5,000 random configurations. A task counts as trivial if at least 1% of them land within 0.1 points of the best.
  - One task, xgboost_1493 (3.6%), was trivial and was replaced by a seeded redraw, xgboost_40982.
  - File: `results_v3/calibration/task_screen.json`.

### Step 4 — The methods compared
- **EvoSynth**, in four variants:
  - default (islands);
  - shared population (one population, AMALGAM-style shares per optimizer);
  - rank-normalised composite reward;
  - cost-aware reward (composite score per unit of training cost).
  - All variants use population 40, 500 evaluations, 5 Tier 1 iterations, a checkpoint every 3 iterations, a stratified tier split, composite weights 0.30/0.25/0.15/0.15/0.15, UCB1 c = 0.1 and swap margin 0.10.
- **EvoSynth's own optimizers alone** (GA, PSO, DE, CMA-ES): the same code, one optimizer with population 40 and the whole budget. They show whether the portfolio beats its best member.
- **Nevergrad** NGOpt, DE, PSO and CMA, in two versions each:
  - **typed**: real, integer, log-scale and categorical parameters;
  - **array**: the plain [0,1]^d vector.
  - Neither version was uniformly better in the pilot, so both run.
- **Optuna TPE** and **Random Search**.

### Step 5 — Statistics, fixed before the main study
- The unit of comparison is the seed mean of the selected test score per task.
- Over the 12 tasks:
  - mean rank;
  - mean normalised score;
  - Friedman test, then the Nemenyi critical difference;
  - Wilcoxon signed-rank tests with Holm correction;
  - win/tie/loss with a tie threshold of 0.05 points.
- Easy and hard targets, evaluations and compute to target, overtuning, and gap closed (only reported when the oracle gap is at least 0.05). The definitions are in `results_v3/summary/bench_tests.md`.
- Compute is compared task by task (added after the first version of this report, see step 9b): the expected running time (ERT) to each target and the total compute per run, as geometric-mean ratios with Wilcoxon tests over the tasks (`bench_compute.md`).

### Step 6 — Pilot study, then fixes
- **The pilot:** 5 tasks × 3 seeds × 14 methods (`results_v3/pilot/`).
- **Problems it exposed:**
  - one trivial task;
  - an unstable gap-closed ratio when the oracle gap is tiny;
  - NGOpt handicapped by the untyped parametrization;
  - repeated plot colours.
- **Fixes:** task screening, typed Nevergrad, the hard target and the gap-closed guard. Committed before the main study.

### Step 7 — Main study
- 12 tasks × 5 seeds × 18 methods = **1,080 runs**, no failures (`results_v3/bench/`, summary in `results_v3/summary/`).
- This gives Tables A1–A3.

### Step 8 — Ablations
- 20 one-factor changes of EvoSynth and 2 of Random Search, on seeds 0–2. Each is paired with its own default run on the same seeds: **828 runs** (`results_v3/ablation/`).
- They went to a separate folder so they would not distort the main ranking.

### Step 9 — Confirmation on fresh seeds
- The one promising ablation (random tier split) was picked after looking at the data. It was therefore re-tested on **new seeds 5–9**, with the decision rule written down before running (`plans/paper-notes.md`).
- **The rule:** two-sided Wilcoxon over the 12 tasks, α = 0.05; the change becomes the default only if it is significant and positive.
- The cost-aware variant was re-tested alongside it: **240 runs** (`results_v3/confirm/`).
- **Result:** the random tier split was rejected. Against the EvoSynth default, the cost-aware variant saved compute on these seeds (0.84× per task) but lost 0.32 points (not significant, p = 0.064) (Table C).

### Step 9b — Compute claim checked task by task, and replicated on fresh seeds
- Writing the paper's claims, the earlier compute figures turned out to be pooled over the tasks, so a few expensive tasks dominated them. Compared task by task, the "2.5–4× less compute to target" claim did not hold. `evosynth summary` now writes the per-task comparison (`bench_compute.md`, Table A4).
- One claim remained on seeds 0–4: cost-aware EvoSynth uses less total compute than DE at the same score. Because it was found after looking at the data, it was re-tested on the fresh seeds 5–9, where EvoSynth had already run. DE and PSO alone were run there too (plan `v3-confirm-iso`, **120 runs**).
- **The decision rule, written down before the run** (`plans/paper-notes.md`):
  - compute: Wilcoxon over the 12 tasks on the log ratio of total compute, p < 0.05 and ratio below 1;
  - score: no significant difference and a mean difference within ±0.2 points.
- **Result:** both conditions met. Ratio 0.73 (less on 10 of 12 tasks, p = 0.034); score −0.06 points (p = 0.11).

### Step 10 — Real case study
- The protocol is the same as v2 (chapter 08, § 1):
  - seed 42;
  - test rows split off first;
  - 10,000 search rows with 2-fold stratified CV;
  - boosted models stop early on 15% of the training fold;
  - 500 evaluations;
  - confirm-before-select (top 5 re-scored with 5-fold CV);
  - one retraining on all training rows, scored once on the test rows;
  - inference cost measured on the test rows.
- **Before side.** Poker Hand and HIGGS had no v2 run, so they got the full v2-style comparison: EvoSynth, Random Search, Optuna, FLAML and the untuned defaults. Covertype and Adult reuse v2.
- **After side, on all four datasets:**
  - EvoSynth cost-aware, shared population, and without feature engineering;
  - Nevergrad NGOpt.

### Step 11 — A bug found on Poker Hand, diagnosed and fixed
- **The symptom.** On Poker Hand every method had a CV score of about 93–94, but the test scores ranged from 69 to 99. EvoSynth's selected models scored only 81.
- **The diagnosis.**
  - The poor results reproduced exactly, so they were not random.
  - Every bad model was a LightGBM that had stopped after 12–35 trees.
  - Its validation loss rose for 100+ rounds and then fell again. The cause: Poker Hand's rarest classes have 1 and 14 training rows, and LightGBM's default `min_child_weight` (0.001) lets their tiny hessians produce extreme leaf values.
  - Early-stopping patience of 30, 50 or 100 did not help.
  - Setting `min_child_weight` to 0.1 or more made every LightGBM configuration score 99.2–99.3.
- **The fix.** A new setting, `evaluation.lgbm_min_child_weight = 0.1`, used in both the search and the retraining.
  - Every affected Poker Hand run was redone; the old ones are kept in `results_v3/superseded/`.
  - Retraining the Adult and HIGGS selections with the fix changed them by at most 0.01 points, so those runs stand.

### Step 12 — Summaries and the before/after comparison
- `evosynth summary --results-dir results_v3` builds all tables and figures in `results_v3/summary/` (the data behind Tables A1–A3 and B).
- `evosynth compare` builds `results_v3/comparison/`, which places v2 and v3 side by side.

### Step 13 — Fair wall-clock timing
- EvoSynth's raw search times on real data looked 2–4× shorter than the baselines', but EvoSynth evaluated 8 candidates at a time and the baselines one.
- So EvoSynth (cost-aware) was rerun on all four datasets with **one evaluation thread** (`run.max_workers=1`), like Random Search, Optuna and NGOpt (1 December 2026, 17:54–20:02). Its rows are also in Table B.
- Search time and held-out test score, one evaluation thread each; the fastest per dataset in bold:

<!-- TABLE T -->

- **There is no time win.** With equal parallelism EvoSynth is never the fastest tuner. Its total over the four datasets is about the same as NGOpt's, about 11% more than Optuna's and about 12% less than Random Search's.
- **Search time depends heavily on which models a search tries.** Forests with interaction features, as on Covertype, are slow to train whatever the search method.
- **The 1-worker runs chose a different model on three of the four datasets** (Covertype, Poker Hand and HIGGS; the test scores differ by 0.05–0.11 points). The cause is the cost-aware reward: it divides by the *measured* evaluation time, which changes with the number of threads. The bandit's decisions, and with them the search path, therefore depend on the machine. The default reward's efficiency term also uses measured time. A cost signal that does not depend on the machine, such as a predicted training cost (as in the benchmark), would make runs reproducible across machines.

---

## 6. Limitations

- **Wall-clock time** was compared with one evaluation thread per method (step 13). EvoSynth's parallel evaluation is an engineering speed-up that other tuners can also use, so it is not counted as a win.
- **Rewards that use measured time make runs machine-dependent.** With the cost-aware reward, the same seed followed a different search path with 1 and 8 threads (step 13).
- **The real case study uses one seed.** Differences between tuners under about 0.2 points are within run-to-run variation.
- **The benchmark is a surrogate.** Scores and costs are YAHPO model predictions of real training runs, plus calibrated noise. Compute is predicted training time, not measured time.
- **EvoSynth does not beat its best member.** Its gap closed is negative, and against the per-task best isolated optimizer it rarely wins (Table A1, last column). Its advantage is reaching DE's level with less total compute, not reaching a higher level.
- **The compute advantage is against DE only.** PSO alone, the second-best single optimizer, is not significantly different from EvoSynth in score or compute. Which single optimizer is best is only known after running them all; that is the case for a portfolio, but the evidence for it is modest.
- **Twelve tasks give the tests little power.** Most per-task differences in compute to target are not significant; more tasks would be needed to settle them.

---

## 7. Reproducing everything

```bash
# benchmark studies (use the .venv: YAHPO and Nevergrad are installed there)
.venv/Scripts/python tools/run_experiments.py v3-main      --results-dir results_v3
.venv/Scripts/python tools/run_experiments.py v3-ablation  --results-dir results_v3/ablation
.venv/Scripts/python tools/run_experiments.py v3-confirm   --results-dir results_v3/confirm
.venv/Scripts/python tools/run_experiments.py v3-confirm-iso --results-dir results_v3/confirm
# real case study (hours; the runner logs each job's time in results_v3/runner.log)
.venv/Scripts/python tools/run_experiments.py v3-real-before --results-dir results_v3
.venv/Scripts/python tools/run_experiments.py v3-real-after  --results-dir results_v3
# tables, figures, comparison
.venv/Scripts/python -m evosynth summary --results-dir results_v3
.venv/Scripts/python -m evosynth compare
```

Every runner job is skipped if its `manifest.json` already says `completed`, so an interrupted plan resumes where it stopped.

---

## Quiz

**1.** Why is EvoSynth's result called a "win on compute" and not a "win on time"?

<details><summary>Answer</summary>

Compute sums the training cost of every evaluation, so it does not depend on how many evaluations run in parallel; on it, cost-aware EvoSynth uses about a quarter less than DE at the same score, on two seed sets. Wall time on real data looked shorter for EvoSynth only because it evaluated 8 candidates in parallel and the baselines one. With one evaluation thread for every method, EvoSynth's wall time is in the middle of the four tuners, so there is no time win.
</details>

**2.** Why does the benchmark add noise to the surrogate's prediction?

<details><summary>Answer</summary>

A real search only sees a noisy CV score. Without noise, the selected configuration would always be the true best seen, and overtuning (selecting by a lucky score) could not occur. The noise level, σ = 0.36 points, was measured from real 2-fold CV on the four datasets.
</details>

**3.** The random tier split looked good in the ablations (+0.35, 9/0/3). Why is it not the new default?

<details><summary>Answer</summary>

It was picked after looking at 20 ablations, so a good result could be luck. It was re-tested on fresh seeds with a rule fixed in advance (significant and positive), and there it was −0.52 (5/0/7, p = 0.27).
</details>

**4.** What does a negative "gap closed" mean?

<details><summary>Answer</summary>

EvoSynth scored below the single best of its own optimizers (DE) over the tasks. Choosing among optimizers per task did not yet beat always using the best one.
</details>

**5.** Why did near-identical LightGBM configurations on Poker Hand score anywhere from 69 to 99 before the fix?

<details><summary>Answer</summary>

The two rarest classes (1 and 14 training rows) gave tiny hessians, so with `min_child_weight` 0.001 LightGBM produced extreme leaf values and its validation loss rose for over 100 rounds before falling. Early stopping (patience 10) halted at 12–35 trees in some runs and not in others. With `min_child_weight` 0.1 every configuration scores 99.2–99.3.
</details>
