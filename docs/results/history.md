# Corrections and History

EvoSynth went through three versions. Each time, a closer look found problems in the code, in the protocol or in a claim, and each was fixed and re-measured. This page lists them, so that every number on this site can be traced to the version that produced it.

| Version | When | What it is |
|---|---|---|
| **v1** | Panel review, 19 November 2026 | The first complete system. One unseeded run on Covertype |
| **v2** | 25–27 November 2026 | The corrected system: reproducible, with fixed optimizers, held-out test rows and the same selection and refit for every method. First run on Covertype and Adult |
| **v3** | 30 November – 2 December 2026 | Improvements agreed with the project guide: surrogate benchmark, Nevergrad baselines, statistics over many tasks, new reward and selection options, a shared-population mode, a real-data study and pre-registered confirmation runs |

Only results of the same version are compared directly. The v1 files are archived unchanged (git tag `v1-panel-review`).

## Timeline

| Date | What was corrected | Effect |
|---|---|---|
| 25 Nov | Restructure: dead code removed (a synthetic "pathological" benchmark, a breast-cancer demo, an unused population manager), one package, all settings in `settings/`, one folder per run | No change in behaviour, checked against a seeded reference run |
| 26 Nov | **Randomness:** global NumPy state; CMA-ES reseeded itself from the clock | One seed now reproduces a run exactly |
| 26 Nov | **Engine:** the bandit only kept records while an inline formula decided; efficiency was a constant; trend equalled speed; diversity measured score spread; the tier split gave GA the best members; Tier 2 sometimes never reached a checkpoint; injections and elite sharing bypassed the optimizers' state | The bandit decides; all five signals are measured; stratified split; automatic checkpoint interval; `inject` keeps state consistent |
| 26 Nov | **CMA-ES** reported its seeds with its first generation, so most updates were refused, silently | One update per generation; failures are reported |
| 26 Nov | **PSO** re-evaluated its seeds and moved only the first particles; **DE** used pooled instead of one-to-one selection | Corrected optimizers |
| 26 Nov | **Data:** test rows could overlap the search sample; imbalanced binary data scored by accuracy; early stopping on the fold being scored; failed folds silently scored 0.5 | Test rows split off first; ROC AUC for binary data; early stopping on a training slice; failures score 0 and are counted |
| 26 Nov | **Protocol:** baselines were refitted with default settings and 150 trees while EvoSynth got its tuned configuration; no confirmation step | One shared confirm-before-select and refit for every method |
| 26 Nov | **Measurements:** the ablation used hard-coded values for EvoSynth's diversity and UCB; untuned scores had no generating script; the 11.5× speed-up came from a synthetic dataset; latency and model size were estimates | All measured by commands: speed-up 6.1×, latency 12.5 ms, model 470 MB on Covertype |
| 27 Nov | **v1 claims withdrawn:** 94.05% on Covertype and a 4.25-point lead over Optuna | v2: 93.89%, tied with random search (93.89) and Optuna (93.87) |
| 28 Nov | **Framing:** reviewers noted that combining optimizers is not new and islands keep them apart | Framing changed to a measured portfolio; a shared-population mode added |
| 30 Nov | Published v2 results protected from being overwritten | `results/` frozen; new runs in `results_v3/` |
| 30 Nov | **Poker Hand:** XGBoost failed folds when early-stopping rows contained a class missing from training | Such rows are dropped from the early-stopping slice |
| 30 Nov | **Benchmark design (after the pilot):** one task saturated; NGOpt crippled by a plain-array view of the space; an unstable "gap closed" statistic | Task replaced; typed parametrization (both reported); guard on the statistic |
| 1 Dec | **Pre-registered check:** the best ablation (random tier split, +0.35 points) did not replicate on fresh seeds (−0.52) | Rejected; default kept |
| 1 Dec | **Poker Hand LightGBM:** near-identical configurations scored 69–99% on test (ultra-rare classes, `min_child_weight` 0.001) | `min_child_weight` 0.1: all 99.2–99.3%; runs redone |
| 1 Dec | **Wall-clock:** EvoSynth ran 8 threads and the baselines 1, so it looked 2–4× faster | Rerun with one thread: **no time win** |
| 1 Dec | **Compute claim:** "2.5–4× less compute to target than DE" and "15–29% less compute" came from figures pooled over tasks | Per task: no significant saving to a target; total compute 0.77× DE, **replicated** at 0.73× on fresh seeds |
| 1 Dec | **Documents:** Poker Hand has 9 classes (not 10); `rbv2_super` has 6 learners (not 8); several counts; a claimed deploy workflow that did not exist; `evosynth summary` defaulted to the frozen folder | Corrected in the paper, report, handbook and docs |
| 2 Dec | Published records contained local file paths | Replaced by `.` in the EvoSynth-Bench v3.0.0 release |
| 2 Dec | Experiment commands still defaulted to the frozen `results/` folder, so `evosynth run` stopped with an error | Default changed to `results_v3/` |

## The most important corrections

### The v1 results

The v1 numbers came from one unseeded run with three faulty optimizers, test rows that could overlap the search data, and baselines refitted worse than EvoSynth. The 4.25-point lead over Optuna was mostly that unequal refit: with the same confirm-and-refit for every method, all three tuners tie on Covertype.

### The compute claim

The first v3 report compared compute with medians pooled over all 12 tasks and over the runs that reached the target. Compute differs by orders of magnitude between tasks, so a few expensive tasks dominated the pooled figure, and failed runs were left out. Compared task by task with the COCO platform's expected running time, compute *to a target* is not significantly lower. What survives is **total** compute against DE, and only after a replication on fresh seeds under a rule written down before the runs.

### Wall-clock time

Timing comparisons are only fair at equal parallelism. With one evaluation thread for every tuner, EvoSynth's total search time on four datasets (125 min) lies between Optuna's (113) and random search's (142).

The project handbook explains each correction in detail: what was wrong, how it was found, what changed and what it did to the results.
