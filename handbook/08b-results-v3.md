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

| # | Method | Kind | Mean rank ↓ | Test acc. (%) ↑ | Normalised ↑ | Overtuning ↓ | EvoSynth default vs it: W/T/L | Holm p | vs best single optimizer per task: W/T/L |
| ---: | --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| 1 | DE alone | one optimizer alone | **3.83** | 90.73 | 0.906 | 0.087 | 2/1/9 | 0.239 | 0/5/7 |
| 2 | **EvoSynth shared population** | EvoSynth | 4.83 | 90.63 | 0.875 | 0.051 | 4/2/6 | 1.000 | 1/2/9 |
| 3 | **EvoSynth rank-normalised reward** | EvoSynth | 4.92 | 90.42 | 0.870 | 0.126 | 2/4/6 | 0.386 | 0/3/9 |
| 4 | **EvoSynth cost-aware reward** | EvoSynth | 5.17 | 90.72 | 0.885 | 0.087 | 3/2/7 | 1.000 | 0/1/11 |
| 5 | PSO alone | one optimizer alone | 5.25 | 90.93 | 0.888 | 0.069 | 5/1/6 | 0.761 | 0/6/6 |
| 6 | **EvoSynth default (islands)** | EvoSynth | 5.75 | 90.35 | 0.851 | 0.102 | — | — | 0/2/10 |
| 7 | CMA-ES alone | one optimizer alone | 7.50 | 89.95 | 0.806 | 0.066 | 8/1/3 | 0.606 | 0/0/12 |
| 8 | Nevergrad CMA (typed) | external | 8.33 | 89.81 | 0.765 | 0.132 | 9/1/2 | 0.239 | 0/0/12 |
| 9 | Nevergrad DE (typed) | external | 8.50 | 89.68 | 0.760 | 0.077 | 9/0/3 | 0.215 | 0/0/12 |
| 10 | Nevergrad DE (array) | external | 9.67 | 89.56 | 0.714 | 0.092 | 11/0/1 | 0.110 | 1/0/11 |
| 11 | Optuna TPE | external | 10.75 | 89.50 | 0.673 | 0.056 | 11/0/1 | **0.021** | 0/0/12 |
| 12 | GA alone | one optimizer alone | 11.50 | 89.22 | 0.639 | 0.078 | 11/0/1 | **0.038** | 0/1/11 |
| 13 | Random Search | external | 12.92 | 88.35 | 0.551 | 0.093 | 11/1/0 | **0.017** | 0/0/12 |
| 14 | Nevergrad NGOpt (array) | external | 13.83 | 87.28 | 0.417 | 0.051 | 11/0/1 | **0.038** | 0/1/11 |
| 15 | Nevergrad PSO (array) | external | 13.83 | 88.08 | 0.429 | 0.053 | 11/0/1 | **0.021** | 0/1/11 |
| 16 | Nevergrad PSO (typed) | external | 14.67 | 87.72 | 0.396 | 0.077 | 11/0/1 | **0.017** | 0/0/12 |
| 17 | Nevergrad CMA (array) | external | 14.83 | 87.65 | 0.278 | 0.104 | 11/0/1 | **0.029** | 1/0/11 |
| 18 | Nevergrad NGOpt (typed) | external | 14.92 | 87.90 | 0.403 | 0.097 | 11/1/0 | **0.017** | 0/0/12 |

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

| # | Method | Easy: runs reached | Easy: evaluations ↓ | Easy: compute (s) ↓ | Hard: runs reached | Hard: evaluations ↓ | Hard: compute (s) ↓ | Total compute per run (s) ↓ |
| ---: | --- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1 | DE alone | 51/60 | 134 | 4,167 | 50/60 | 240 | 6,261 | 44,184 |
| 2 | **EvoSynth shared population** | 50/60 | 91 | 3,323 | 44/60 | 163 | 4,432 | 41,418 |
| 3 | **EvoSynth rank-normalised reward** | 51/60 | 102 | **996** | 46/60 | 258 | 2,555 | 40,396 |
| 4 | **EvoSynth cost-aware reward** | 54/60 | 114 | 1,408 | 46/60 | 243 | 3,371 | 35,453 |
| 5 | PSO alone | 49/60 | 67 | 2,193 | 44/60 | 102 | 2,974 | 56,825 |
| 6 | **EvoSynth default (islands)** | 51/60 | 102 | 1,001 | 48/60 | 258 | 2,555 | 41,896 |
| 7 | CMA-ES alone | 49/60 | 148 | 3,120 | 43/60 | 251 | 4,581 | 49,113 |
| 8 | Nevergrad CMA (typed) | 48/60 | 93 | 1,229 | 36/60 | 155 | **1,804** | 57,847 |
| 9 | Nevergrad DE (typed) | 50/60 | 130 | 2,871 | 37/60 | 272 | 4,280 | 41,939 |
| 10 | Nevergrad DE (array) | 45/60 | 150 | 2,097 | 31/60 | 281 | 3,543 | **31,993** |
| 11 | Optuna TPE | 43/60 | **49** | 2,614 | 32/60 | **97** | 2,494 | 74,461 |
| 12 | GA alone | 43/60 | 128 | 1,808 | 20/60 | 231 | 1,806 | 34,169 |
| 13 | Random Search | 28/60 | 192 | 6,828 | 13/60 | 157 | 6,476 | 30,333 |
| 14 | Nevergrad NGOpt (array) | 22/60 | 42 | 558 | 14/60 | 162 | 1,322 | 18,496 |
| 15 | Nevergrad PSO (array) | 22/60 | 127 | 2,118 | 16/60 | 161 | 5,499 | 20,022 |
| 16 | Nevergrad PSO (typed) | 22/60 | 104 | 2,177 | 8/60 | 117 | 2,312 | 25,471 |
| 17 | Nevergrad CMA (array) | 26/60 | 70 | 932 | 8/60 | 157 | 1,091 | 9,228 |
| 18 | Nevergrad NGOpt (typed) | 25/60 | 220 | 2,744 | 8/60 | 279 | 2,063 | 26,627 |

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

| EvoSynth variant | Seeds | Against | Total compute: ratio ↓ | Tasks less / more | p | p (Holm) | ERT easy: ratio ↓ | ERT hard: ratio ↓ | Score difference (points) ↑ | Score W/T/L | p |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| EvoSynth cost-aware | 0–4 | DE alone | **0.77** | 11 / 1 | 0.002 | 0.023 | 0.68 | 0.87 | -0.01 | 3/2/7 | 0.622 |
| EvoSynth cost-aware | 0–4 | PSO alone | 0.76 | 8 / 4 | 0.176 | 1.000 | 0.91 | 0.95 | -0.20 | 5/1/6 | 0.622 |
| EvoSynth cost-aware | 0–4 | CMA-ES alone | 0.88 | 9 / 3 | 0.204 | 1.000 | 0.67 | 0.63 | +0.77 | 7/3/2 | 0.092 |
| EvoSynth cost-aware | 0–4 | GA alone | **1.54** | 2 / 10 | 0.012 | 0.183 | 0.78 | 0.56 | +1.50 | 10/1/1 | 0.002 |
| EvoSynth cost-aware | 0–4 | Optuna TPE | 0.92 | 6 / 6 | 0.970 | 1.000 | 0.62 | 0.49 | +1.23 | 10/1/1 | 0.002 |
| EvoSynth cost-aware | 0–4 | Random Search | 0.95 | 8 / 4 | 0.733 | 1.000 | 0.16 | 0.19 | +2.37 | 10/2/0 | 0.001 |
| EvoSynth cost-aware | 0–4 | Nevergrad NGOpt (typed) | 1.31 | 5 / 7 | 0.151 | 1.000 | 0.28 | 0.29 | +2.82 | 11/1/0 | 0.000 |
| EvoSynth cost-aware | 0–4 | EvoSynth default (islands) | 0.99 | 6 / 6 | 0.850 | 1.000 | 0.92 | 0.97 | +0.37 | 7/2/3 | 0.204 |
| EvoSynth cost-aware | 5–9 | DE alone | **0.73** | 10 / 2 | 0.034 | 0.171 | 0.91 | 0.91 | -0.06 | 3/1/8 | 0.110 |
| EvoSynth cost-aware | 5–9 | PSO alone | 1.30 | 3 / 9 | 0.110 | 0.330 | 1.89 | 1.89 | +0.46 | 3/2/7 | 0.380 |
| EvoSynth cost-aware | 5–9 | EvoSynth default (islands) | **0.84** | 8 / 4 | 0.034 | 0.171 | 1.09 | 1.09 | -0.32 | 2/3/7 | 0.064 |
| EvoSynth default | 0–4 | DE alone | **0.78** | 10 / 2 | 0.007 | 0.102 | 0.74 | 0.90 | -0.38 | 2/1/9 | 0.034 |
| EvoSynth default | 0–4 | PSO alone | 0.76 | 7 / 5 | 0.233 | 1.000 | 0.99 | 0.98 | -0.57 | 5/1/6 | 0.519 |
| EvoSynth default | 0–4 | CMA-ES alone | 0.89 | 8 / 4 | 0.204 | 1.000 | 0.73 | 0.65 | +0.40 | 8/1/3 | 0.151 |
| EvoSynth default | 0–4 | GA alone | **1.56** | 2 / 10 | 0.003 | 0.055 | 0.85 | 0.62 | +1.13 | 11/0/1 | 0.003 |
| EvoSynth default | 0–4 | Optuna TPE | 0.93 | 6 / 6 | 0.850 | 1.000 | 0.68 | 0.51 | +0.85 | 11/0/1 | 0.001 |
| EvoSynth default | 0–4 | Random Search | 0.96 | 7 / 5 | 0.791 | 1.000 | 0.18 | 0.19 | +2.00 | 11/1/0 | 0.001 |
| EvoSynth default | 0–4 | Nevergrad NGOpt (typed) | 1.32 | 4 / 8 | 0.176 | 1.000 | 0.30 | 0.33 | +2.45 | 11/1/0 | 0.001 |
| EvoSynth default | 5–9 | DE alone | 0.86 | 7 / 5 | 0.266 | 0.266 | 0.83 | 0.83 | +0.27 | 4/3/5 | 0.622 |
| EvoSynth default | 5–9 | PSO alone | **1.54** | 2 / 10 | 0.034 | 0.171 | 1.80 | 1.80 | +0.79 | 6/1/5 | 0.339 |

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

| Task | Easy / hard target | Evo default | Evo shared | Evo cost | Evo rank | DE alone | PSO alone | Optuna | Random | NGOpt | Best of all 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ranger_31<br><span class="sd">9-D</span> | 75.83<br>76.62 | 77.15<br><span class="sd">± 0.35</span> | 76.75<br><span class="sd">± 0.70</span> | 77.18<br><span class="sd">± 0.51</span> | 77.23<br><span class="sd">± 0.41</span> | **77.38**<br><span class="sd">± 0.38</span> | 76.51<br><span class="sd">± 0.50</span> | 76.67<br><span class="sd">± 0.88</span> | 75.83<br><span class="sd">± 0.37</span> | 75.87<br><span class="sd">± 0.33</span> | DE alone<br>77.38 |
| ranger_334<br><span class="sd">9-D</span> | 95.49<br>98.36 | 98.79<br><span class="sd">± 0.19</span> | 98.79<br><span class="sd">± 0.19</span> | 98.67<br><span class="sd">± 0.29</span> | 98.85<br><span class="sd">± 0.08</span> | **98.86**<br><span class="sd">± 0.21</span> | 98.28<br><span class="sd">± 0.49</span> | 98.43<br><span class="sd">± 0.34</span> | 95.49<br><span class="sd">± 1.77</span> | 91.54<br><span class="sd">± 4.00</span> | DE alone<br>98.86 |
| ranger_41027<br><span class="sd">9-D</span> | 86.62<br>87.17 | 87.12<br><span class="sd">± 0.29</span> | 87.55<br><span class="sd">± 0.17</span> | 87.27<br><span class="sd">± 0.41</span> | 87.22<br><span class="sd">± 0.26</span> | 87.42<br><span class="sd">± 0.21</span> | **87.73**<br><span class="sd">± 0.20</span> | 86.81<br><span class="sd">± 0.66</span> | 86.62<br><span class="sd">± 0.55</span> | 86.14<br><span class="sd">± 0.31</span> | PSO alone<br>87.73 |
| super_14<br><span class="sd">39-D</span> | 89.64<br>90.21 | 90.36<br><span class="sd">± 1.47</span> | 89.23<br><span class="sd">± 1.26</span> | 90.45<br><span class="sd">± 1.64</span> | 90.56<br><span class="sd">± 1.37</span> | 90.62<br><span class="sd">± 1.28</span> | 90.06<br><span class="sd">± 1.28</span> | 90.57<br><span class="sd">± 2.09</span> | 89.64<br><span class="sd">± 0.58</span> | 87.56<br><span class="sd">± 0.17</span> | Nevergrad CMA (array)<br>91.31 |
| super_1475<br><span class="sd">39-D</span> | 67.00<br>70.67 | 71.62<br><span class="sd">± 3.57</span> | 73.53<br><span class="sd">± 5.52</span> | 74.73<br><span class="sd">± 4.20</span> | 71.78<br><span class="sd">± 2.63</span> | 73.98<br><span class="sd">± 2.04</span> | **77.28**<br><span class="sd">± 9.64</span> | 70.55<br><span class="sd">± 6.42</span> | 67.00<br><span class="sd">± 1.30</span> | 67.93<br><span class="sd">± 4.42</span> | PSO alone<br>77.28 |
| super_1501<br><span class="sd">39-D</span> | 96.69<br>96.62 | 96.65<br><span class="sd">± 0.21</span> | 96.61<br><span class="sd">± 0.52</span> | 96.72<br><span class="sd">± 0.22</span> | 96.64<br><span class="sd">± 0.21</span> | 96.51<br><span class="sd">± 0.36</span> | **96.89**<br><span class="sd">± 0.08</span> | 96.33<br><span class="sd">± 0.68</span> | 96.69<br><span class="sd">± 0.26</span> | 96.68<br><span class="sd">± 0.24</span> | PSO alone<br>96.89 |
| super_300<br><span class="sd">39-D</span> | 98.17<br>98.16 | 98.31<br><span class="sd">± 0.35</span> | 98.24<br><span class="sd">± 0.39</span> | 98.13<br><span class="sd">± 0.38</span> | **98.35**<br><span class="sd">± 0.33</span> | 98.19<br><span class="sd">± 0.21</span> | 98.33<br><span class="sd">± 0.39</span> | 98.16<br><span class="sd">± 0.94</span> | 98.17<br><span class="sd">± 0.24</span> | 97.68<br><span class="sd">± 0.35</span> | EvoSynth rank-normalised reward<br>98.35 |
| super_375<br><span class="sd">39-D</span> | 97.77<br>97.82 | 98.24<br><span class="sd">± 0.28</span> | **98.50**<br><span class="sd">± 0.22</span> | 98.08<br><span class="sd">± 0.52</span> | 98.12<br><span class="sd">± 0.43</span> | 98.32<br><span class="sd">± 0.10</span> | 97.79<br><span class="sd">± 0.61</span> | 97.63<br><span class="sd">± 0.78</span> | 97.77<br><span class="sd">± 0.31</span> | 97.25<br><span class="sd">± 0.21</span> | EvoSynth shared population<br>98.50 |
| super_40975<br><span class="sd">39-D</span> | 98.80<br>98.72 | **98.89**<br><span class="sd">± 0.09</span> | 98.83<br><span class="sd">± 0.13</span> | 98.89<br><span class="sd">± 0.05</span> | 98.87<br><span class="sd">± 0.10</span> | 98.86<br><span class="sd">± 0.04</span> | 98.69<br><span class="sd">± 0.28</span> | 98.47<br><span class="sd">± 0.50</span> | 98.80<br><span class="sd">± 0.10</span> | 97.94<br><span class="sd">± 0.87</span> | EvoSynth default (islands)<br>98.89 |
| xgboost_1480<br><span class="sd">15-D</span> | 75.47<br>76.49 | 76.71<br><span class="sd">± 0.47</span> | **77.80**<br><span class="sd">± 1.59</span> | 77.23<br><span class="sd">± 1.15</span> | 77.12<br><span class="sd">± 0.97</span> | 77.21<br><span class="sd">± 1.36</span> | 77.77<br><span class="sd">± 2.40</span> | 75.83<br><span class="sd">± 1.29</span> | 75.47<br><span class="sd">± 0.35</span> | 75.70<br><span class="sd">± 0.31</span> | EvoSynth shared population<br>77.80 |
| xgboost_40978<br><span class="sd">15-D</span> | 95.57<br>97.24 | 98.34<br><span class="sd">± 0.87</span> | 98.55<br><span class="sd">± 0.95</span> | 98.51<br><span class="sd">± 1.07</span> | 98.28<br><span class="sd">± 0.80</span> | **99.30**<br><span class="sd">± 0.24</span> | 98.51<br><span class="sd">± 1.04</span> | 97.26<br><span class="sd">± 0.48</span> | 95.57<br><span class="sd">± 0.69</span> | 96.56<br><span class="sd">± 0.56</span> | DE alone<br>99.30 |
| xgboost_40982<br><span class="sd">15-D</span> | 83.17<br>87.51 | 92.04<br><span class="sd">± 3.66</span> | 93.18<br><span class="sd">± 1.95</span> | 92.80<br><span class="sd">± 3.54</span> | 92.06<br><span class="sd">± 3.66</span> | 92.12<br><span class="sd">± 2.29</span> | **93.27**<br><span class="sd">± 4.70</span> | 87.25<br><span class="sd">± 2.08</span> | 83.17<br><span class="sd">± 0.91</span> | 84.01<br><span class="sd">± 1.05</span> | PSO alone<br>93.27 |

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

#### Covertype — accuracy

| Method | Kind | Test (%) ↑ | CV (%) | Selected model | Search time (s) | Threads | ms / row ↓ | MB ↓ |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |
| Nevergrad NGOpt | external tuner | **93.95** | 82.10 | ExtraTrees + interactions | 2,929 | 1 | 17.17 | 567.4 |
| **EvoSynth default (islands)**† | EvoSynth | 93.89 | 82.35 | ExtraTrees + interactions | 729 | 8 | 12.46 | 470.5 |
| **EvoSynth cost-aware reward** | EvoSynth | 93.89 | 82.35 | ExtraTrees + interactions | 705 | 8 | 12.83 | 470.5 |
| **EvoSynth shared population** | EvoSynth | 93.89 | 82.35 | ExtraTrees + interactions | 613 | 8 | 9.57 | 360.8 |
| Random Search† | external tuner | 93.89 | 82.10 | ExtraTrees + interactions | 2,547 | 1 | 16.74 | 702.1 |
| Optuna TPE† | external tuner | 93.87 | 82.35 | ExtraTrees + interactions | 2,987 | 1 | 10.39 | 456.1 |
| **EvoSynth cost-aware, 1 worker** | EvoSynth | 93.85 | 82.34 | ExtraTrees + interactions | 2,936 | 1 | 23.18 | 848.3 |
| **EvoSynth without feature engineering** | EvoSynth (ablation) | 92.63 | 80.38 | ExtraTrees | 423 | 8 | 17.89 | 870.5 |
| FLAML† | AutoML system | 92.53 | — | lgbm | 779 | FLAML's own | 5.10 | 128.0 |
| Untuned ExtraTrees† | no tuning | 89.77 | — | ExtraTrees | — | — | 5.36 | 596.0 |
| Untuned RandomForest† | no tuning | 89.09 | — | RandomForest | — | — | 4.92 | 217.2 |
| Untuned XGBoost† | no tuning | 85.58 | — | XGBoost | — | — | 0.55 | 2.0 |
| Untuned LightGBM† | no tuning | 84.69 | — | LightGBM | — | — | 0.46 | 2.4 |

#### Adult — ROC AUC

| Method | Kind | Test (%) ↑ | CV (%) | Selected model | Search time (s) | Threads | ms / row ↓ | MB ↓ |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |
| FLAML† | AutoML system | **93.13** | — | xgboost | 182 | FLAML's own | 1.51 | 6.8 |
| **EvoSynth without feature engineering** | EvoSynth (ablation) | 93.06 | 91.69 | XGBoost | 117 | 8 | 0.33 | 2.2 |
| **EvoSynth shared population** | EvoSynth | 93.00 | 91.74 | XGBoost | 121 | 8 | 0.27 | 0.5 |
| Random Search† | external tuner | 92.98 | 91.50 | XGBoost | 1,145 | 1 | 0.92 | 2.2 |
| **EvoSynth default (islands)**† | EvoSynth | 92.96 | 91.73 | XGBoost | 179 | 8 | 0.26 | 0.4 |
| **EvoSynth cost-aware reward** | EvoSynth | 92.96 | 91.73 | XGBoost | 176 | 8 | 0.27 | 0.4 |
| **EvoSynth cost-aware, 1 worker** | EvoSynth | 92.96 | 91.73 | XGBoost | 383 | 1 | 0.51 | 0.4 |
| Optuna TPE† | external tuner | 92.95 | 91.73 | XGBoost | 195 | 1 | 0.27 | 0.3 |
| Nevergrad NGOpt | external tuner | 92.93 | 91.37 | LightGBM | 829 | 1 | 0.42 | 0.5 |
| Untuned LightGBM† | no tuning | 92.92 | — | LightGBM | — | — | 0.45 | 0.3 |
| Untuned XGBoost† | no tuning | 92.70 | — | XGBoost | — | — | 0.48 | 0.3 |
| Untuned RandomForest† | no tuning | 90.74 | — | RandomForest | — | — | 5.08 | 84.3 |
| Untuned ExtraTrees† | no tuning | 89.15 | — | ExtraTrees | — | — | 5.16 | 205.6 |

#### Poker Hand — accuracy

| Method | Kind | Test (%) ↑ | CV (%) | Selected model | Search time (s) | Threads | ms / row ↓ | MB ↓ |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |
| Optuna TPE | external tuner | **99.43** | 94.12 | XGBoost + interactions | 3,077 | 1 | 0.91 | 4.7 |
| **EvoSynth cost-aware reward** | EvoSynth | 99.31 | 94.13 | LightGBM + interactions | 1,011 | 8 | 1.50 | 4.0 |
| Random Search | external tuner | 99.30 | 93.37 | LightGBM + interactions | 2,310 | 1 | 0.56 | 2.7 |
| Nevergrad NGOpt | external tuner | 99.27 | 93.14 | LightGBM + interactions | 1,540 | 1 | 0.61 | 4.4 |
| **EvoSynth shared population** | EvoSynth | 99.26 | 93.48 | LightGBM + interactions | 1,145 | 8 | 1.09 | 4.1 |
| **EvoSynth default (islands)** | EvoSynth | 99.22 | 93.47 | LightGBM + interactions | 1,090 | 8 | 1.77 | 3.6 |
| **EvoSynth cost-aware, 1 worker** | EvoSynth | 99.22 | 93.47 | LightGBM + interactions | 2,183 | 1 | 0.55 | 3.6 |
| FLAML | AutoML system | 94.96 | — | lgbm | 602 | FLAML's own | 7.63 | 89.6 |
| Untuned XGBoost | no tuning | 75.92 | — | XGBoost | — | — | 0.62 | 2.7 |
| **EvoSynth without feature engineering** | EvoSynth (ablation) | 69.25 | 58.75 | XGBoost | 514 | 8 | 0.49 | 2.8 |
| Untuned RandomForest | no tuning | 65.00 | — | RandomForest | — | — | 4.67 | 512.8 |
| Untuned ExtraTrees | no tuning | 60.82 | — | ExtraTrees | — | — | 5.25 | 1,036.5 |
| Untuned LightGBM | no tuning | 60.59 | — | LightGBM | — | — | 0.48 | 3.0 |

#### HIGGS — ROC AUC

| Method | Kind | Test (%) ↑ | CV (%) | Selected model | Search time (s) | Threads | ms / row ↓ | MB ↓ |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |
| FLAML | AutoML system | **80.87** | — | lgbm | 814 | FLAML's own | 3.89 | 146.7 |
| Untuned LightGBM | no tuning | 80.16 | — | LightGBM | — | — | 0.42 | 0.4 |
| **EvoSynth without feature engineering** | EvoSynth (ablation) | 79.93 | 76.88 | LightGBM | 496 | 8 | 0.46 | 1.4 |
| **EvoSynth default (islands)** | EvoSynth | 79.92 | 77.06 | LightGBM | 770 | 8 | 0.45 | 1.1 |
| **EvoSynth cost-aware reward** | EvoSynth | 79.77 | 76.96 | XGBoost | 741 | 8 | 0.52 | 1.1 |
| Random Search | external tuner | 79.72 | 76.83 | LightGBM | 2,492 | 1 | 0.46 | 1.5 |
| **EvoSynth cost-aware, 1 worker** | EvoSynth | 79.66 | 76.97 | XGBoost | 1,999 | 1 | 0.55 | 2.0 |
| Nevergrad NGOpt | external tuner | 79.59 | 76.94 | XGBoost | 2,241 | 1 | 0.27 | 0.6 |
| Untuned XGBoost | no tuning | 79.50 | — | XGBoost | — | — | 0.28 | 0.5 |
| Optuna TPE | external tuner | 79.34 | 77.01 | LightGBM | 495 | 1 | 0.44 | 0.9 |
| **EvoSynth shared population** | EvoSynth | 79.31 | 76.90 | LightGBM | 404 | 8 | 0.45 | 1.3 |
| Untuned RandomForest | no tuning | 78.98 | — | RandomForest | — | — | 4.65 | 135.9 |
| Untuned ExtraTrees | no tuning | 76.65 | — | ExtraTrees | — | — | 4.74 | 412.3 |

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

| Study | Change | What the change does | Compared with | Accuracy change (points) | W/T/L (12 tasks) | Holm p | Overtuning change (points) | Total compute, pooled (%) | Total compute per task: ratio (cheaper/dearer tasks, p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Confirmation (seeds 5–9) | `cost` | bandit reward = composite score per unit of training cost | EvoSynth default | -0.32 | 2/3/7 | 0.192 | +0.023 | -29.2 | 0.841 (8/4, p 0.034) |
| Confirmation (seeds 5–9) | `tier_random` | random tier split instead of stratified (islands get a uniform random share) | EvoSynth default | -0.52 | 5/0/7 | 0.266 | +0.005 | -27.1 | 0.837 (9/3, p 0.092) |
| Confirmation (seeds 5–9) | `cost_tier_random` | cost-aware reward and random tier split together | EvoSynth default | -0.98 | 3/1/8 | 0.220 | +0.025 | -35.7 | 0.773 (10/2, p 0.042) |
| Ablation (seeds 0–2) | `w_fitness_down` | composite weight of fitness x0.5 (default 0.3), other weights rescaled to sum to 1 | EvoSynth default | +0.43 | 7/4/1 | 0.594 | -0.022 | -5.1 | 1.065 (1/10, p 0.042) |
| Ablation (seeds 0–2) | `w_efficiency_down` | composite weight of efficiency x0.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | +0.37 | 6/6/0 | 0.594 | -0.005 | +4.4 | 1.042 (1/6, p 0.219) |
| Ablation (seeds 0–2) | `w_trend_up` | composite weight of trend x1.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | +0.36 | 4/7/1 | 1.000 | -0.021 | +5.1 | 1.020 (1/6, p 0.297) |
| Ablation (seeds 0–2) | `tier_random` | random tier split instead of stratified (islands get a uniform random share) | EvoSynth default | +0.35 | 9/0/3 | 0.594 | -0.046 | -37.3 | 0.948 (5/7, p 0.791) |
| Ablation (seeds 0–2) | `swap_0.20` | swap margin 0.20 (default 0.10): how far a Tier 1 optimizer must lead before it replaces a Tier 2 one | EvoSynth default | +0.26 | 3/8/1 | 1.000 | -0.003 | +4.4 | 1.000 (1/5, p 0.438) |
| Ablation (seeds 0–2) | `w_speed_down` | composite weight of speed x0.5 (default 0.25), other weights rescaled to sum to 1 | EvoSynth default | +0.20 | 5/6/1 | 1.000 | -0.002 | -9.8 | 1.018 (2/7, p 0.359) |
| Ablation (seeds 0–2) | `w_speed_up` | composite weight of speed x1.5 (default 0.25), other weights rescaled to sum to 1 | EvoSynth default | +0.15 | 4/6/2 | 1.000 | -0.017 | +0.6 | 1.006 (3/4, p 0.812) |
| Ablation (seeds 0–2) | `c_1.0` | UCB1 exploration constant c = 1.0 (default 0.1) | EvoSynth default | +0.13 | 6/6/0 | 0.594 | +0.002 | -1.9 | 0.978 (4/2, p 0.156) |
| Ablation (seeds 0–2) | `c_0.3` | UCB1 exploration constant c = 0.3 (default 0.1) | EvoSynth default | +0.10 | 5/7/0 | 0.938 | -0.004 | -1.8 | 0.985 (2/3, p 0.812) |
| Ablation (seeds 0–2) | `tier_elite` | v1 elite tier split (best members to Tier 1, GA gets the best) | EvoSynth default | +0.09 | 6/1/5 | 1.000 | +0.006 | +1.1 | 1.192 (3/9, p 0.092) |
| Ablation (seeds 0–2) | `swap_0.05` | swap margin 0.05 (default 0.10): how far a Tier 1 optimizer must lead before it replaces a Tier 2 one | EvoSynth default | +0.08 | 4/8/0 | 1.000 | -0.004 | -1.5 | 0.997 (1/3, p 0.875) |
| Ablation (seeds 0–2) | `w_diversity_down` | composite weight of diversity x0.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | +0.08 | 2/9/1 | 1.000 | -0.022 | +0.4 | 1.013 (2/4, p 0.688) |
| Ablation (seeds 0–2) | `w_efficiency_up` | composite weight of efficiency x1.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | +0.08 | 5/6/1 | 0.938 | -0.006 | -6.1 | 0.984 (2/4, p 0.844) |
| Ablation (seeds 0–2) | `w_fitness_up` | composite weight of fitness x1.5 (default 0.3), other weights rescaled to sum to 1 | EvoSynth default | +0.01 | 4/5/3 | 1.000 | -0.003 | -7.6 | 1.006 (6/4, p 1.000) |
| Ablation (seeds 0–2) | `w_trend_down` | composite weight of trend x0.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | +0.01 | 2/10/0 | 1.000 | -0.003 | +0.5 | 1.014 (0/2, p 0.500) |
| Ablation (seeds 0–2) | `c_0.03` | UCB1 exploration constant c = 0.03 (default 0.1) | EvoSynth default | +0.00 | 0/12/0 | 1.000 | +0.000 | +0.0 | 1.000 (0/0, p 1.000) |
| Ablation (seeds 0–2) | `sel_confirm_in_budget` | confirmation evaluations taken from the 500 budget, not added to it | EvoSynth default | -0.01 | 1/8/3 | 1.000 | -0.002 | -3.9 | 0.973 (12/0, p 0.000) |
| Ablation (seeds 0–2) | `w_diversity_up` | composite weight of diversity x1.5 (default 0.15), other weights rescaled to sum to 1 | EvoSynth default | -0.01 | 3/6/3 | 1.000 | -0.020 | -21.2 | 1.012 (4/4, p 0.945) |
| Ablation (seeds 0–2) | `sel_confirm_in_budget` | confirmation evaluations taken from the 500 budget, not added to it | Random Search default | -0.05 | 0/11/1 | 0.500 | +0.000 | -3.6 | 0.962 (12/0, p 0.000) |
| Ablation (seeds 0–2) | `sel_raw` | final pick = best search score, no confirmation | EvoSynth default | -0.09 | 2/3/7 | 0.938 | +0.000 | +0.0 | 1.000 (0/0, p 1.000) |
| Ablation (seeds 0–2) | `sel_raw` | final pick = best search score, no confirmation | Random Search default | -0.11 | 0/4/8 | **0.019** | +0.000 | +0.0 | 1.000 (0/0, p 1.000) |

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

| Dataset | EvoSynth cost-aware, 1 worker: time (s) / test (%) | Optuna TPE: time (s) / test (%) | Random Search: time (s) / test (%) | Nevergrad NGOpt: time (s) / test (%) | EvoSynth's place (of 4) ↓ |
| --- | ---: | ---: | ---: | ---: | :---: |
| Covertype (accuracy) | 2,936 / 93.85 | 2,987 / 93.87 | **2,547** / 93.89 | 2,929 / 93.95 | 3 |
| Adult (ROC AUC) | 383 / 92.96 | **195** / 92.95 | 1,145 / 92.98 | 829 / 92.93 | 2 |
| Poker Hand (accuracy) | 2,183 / 99.22 | 3,077 / 99.43 | 2,310 / 99.30 | **1,540** / 99.27 | 2 |
| HIGGS (ROC AUC) | 1,999 / 79.66 | **495** / 79.34 | 2,492 / 79.72 | 2,241 / 79.59 | 2 |
| **All four datasets** | 7,502 | **6,754** | 8,494 | 7,540 | mean 2.25 |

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
