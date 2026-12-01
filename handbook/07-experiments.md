# 07 — Experiments

Every experiment is one `evosynth` command. All of them share the same dataset splits, evaluator, refit and seeding, so their numbers can be compared directly.

| # | Experiment | Data | Command | Run folder |
|---|---|---|---|---|
| E1 | Search with refit | any tabular dataset | `evosynth run [--full] --dataset NAME` | `results/search/<dataset>/<preset>/seed_<k>/` |
| E2 | Budget scaling | any tabular dataset | `evosynth scale --budget 300 \| 500 \| 1000` | `results/scaling/<dataset>/budget_<n>/seed_<k>/` |
| E3 | Baselines | any tabular dataset | `evosynth baselines --test all \| defaults \| random \| optuna \| flaml` | `results/baselines/<dataset>/<baseline>/seed_<k>/` |
| E4 | Ablation (+ tier-split ablation) | any tabular dataset | `evosynth ablation --setup CVGS-500 [--splits stratified,random,elite]` | `results/ablation/<dataset>/cvgs_<n>/seed_<k>/` |
| E5 | Vision NAS | Fashion-MNIST | `evosynth nas` | `results/nas/fashion_mnist/default/seed_<k>/` |
| E6 | Speed-up | any tabular dataset | `evosynth speedup` | `results/speedup/<dataset>/default/seed_<k>/` |
| E7 | Surrogate benchmark (v3) | 12 YAHPO tasks | `evosynth bench` (in `.venv`) | `results_v3/bench/<task>/<method>[__<variant>]/seed_<k>/` |
| — | Summary tables | all completed runs | `evosynth summary [--results-dir DIR]` | `<results-dir>/summary/` |
| — | Before / after | two results folders | `evosynth compare` | `results_v3/comparison/` |

**Results folders.** `results/` holds the v2 runs published on Zenodo v2.1.0 and is **frozen**: `results/FROZEN.md` makes every command refuse to write there, so they cannot be overwritten. New runs go to `results_v3/` (the default `--results-dir`); the paths in the table are relative to it. The v3 ablations and confirmations are separate folders (`results_v3/ablation/`, `results_v3/confirm/`) so they do not enter the main ranking.

Every run folder contains `manifest.json`, `result.json`, `run.log` and `events.jsonl` (see [02-architecture.md](02-architecture.md) §4). `--seed N` sets the search seed; `--seeds 1,2,3` repeats a command once per seed. `--subsample N` (run, scale, ablation, baselines, speedup) searches on a stratified N-row subset of the dataset's search rows. The panel-review (19 November) outputs are archived unchanged in `results/archive/2026-11-19_covertype_v1/`; they were produced by the v1 code at git tag `v1-panel-review` and are not comparable with the new runs.

## Shared protocol

```mermaid
flowchart LR
    D[Dataset] --> P["partition (data_seed)"]
    P --> TE[test rows]
    P --> SE[search rows]
    P --> TR[train rows]
    SE --> E1["EvoSynth search"] & RS["Random Search"] & OP["Optuna TPE"]
    E1 & RS & OP --> CF["confirm before select"]
    CF --> RF["shared refit on train rows"]
    TR --> RF
    TR --> DF["untuned defaults"] & FL["FLAML"]
    RF & DF & FL --> SC["one score on test rows"]
    TE --> SC
```

- **Splits** (`datasets.partition`, `run.data_seed = 42`): held-out **test rows** split off first; **search rows** for every method's cross-validation; **train rows** for every refit. Test rows are never seen by any search.
- **Search score:** `TabularEvaluator`, 2-fold stratified CV on the search rows, in the dataset's metric (accuracy multiclass, ROC AUC binary); boosted models early-stop on a slice of the training fold.
- **Selection:** confirm before select. The top 5 distinct configurations are re-scored with 5-fold CV and the best confirmed one is selected (`[selection]`). These fits are not counted in the evaluation budget.
- **Refit:** `refit_and_score`: the selected configuration retrained on the train rows (boosted models early-stop on 15% of them), scored once on the test rows, with inference latency and model size measured (`models/inference.py`) and the model saved as `model.pkl`.
- **Same treatment for every tuned method.** Random Search and Optuna use the same evaluator, selection and refit as EvoSynth; only the search strategy differs.

## E1 — Search with refit (`evosynth run`)

- **Presets:** `search_demo` (default: budget 200, pop 40, t1_iters 3, k 2) and `search_full` (`--full`: budget 500, pop 40, t1_iters 5, k 3; k is lowered automatically if Tier 2 would get fewer than two checkpoints).
- **Steps:** the full `DynamicOptimizer` run ([03-engine-internals.md](03-engine-internals.md)), then confirm-before-select and the refit.
- **`result.json`:** metric, best search CV score, selected (confirmed) CV score and configuration, the confirmation table, winning algorithm, failed folds, evaluations, search seconds, and `refit` (test score, train / test rows, inference cost). `--no-refit` stops after selection.

## E2 — Budget scaling (`evosynth scale`)

- **Question:** how do search score and test score change with the budget?
- **Budgets** (`[experiments.scaling]`): 300, 500 (default) and 1000, population 40. `t1_iters = max(3, int(0.03·budget))`, `k = max(2, int(0.02·budget))`, giving Tier 2 about 2, 5 and 13 iterations.
- **Checkpoint:** `checkpoint.json` every 10 evaluations (best score and configuration so far).
- **Result:** as E1, plus the inference cost.

## E3 — Baselines (`evosynth baselines`)

| Baseline (folder) | Search | Final model |
|---|---|---|
| Untuned defaults (`defaults`) | None | Library defaults of XGBoost, LightGBM, RandomForest and ExtraTrees (seeded), trained on the train rows, scored on the test rows; inference measured for each |
| Random Search (`random_search`) | `--trials` uniform random latent vectors, scored with the same evaluator | Confirm-before-select + the shared refit |
| Optuna TPE (`optuna_tpe`) | `--trials` trials of `TPESampler(seed)` over the same latent space; SQLite study `optuna.db`, resumable | Confirm-before-select + the shared refit |
| FLAML (`flaml`) | `AutoML.fit` on the train rows with `--time-budget` seconds, the dataset's metric, estimators lgbm, rf, extra_tree, xgboost | FLAML's own refit; scored on the test rows |
| Nevergrad NGOpt (`ng_ngopt`, v3; `--test ngopt`, not part of `all`) | `--trials` candidates from NGOpt over the same space, typed parametrization; needs the `.venv` | Confirm-before-select + the shared refit |

For a fair comparison, give Random Search and Optuna the same number of evaluations as the EvoSynth run they are compared with, and FLAML the same wall-clock time (the experiment runner does both).

## E4 — Ablation (`evosynth ablation`)

- **Question:** can any single optimizer, running alone, match EvoSynth's coordinated portfolio? And how much does the tier split matter?
- **Setups** (`[experiments.ablation].setups`): CVGS-500 (budget 500) and CVGS-1000 (budget 1000), population 40; comparison mark at 25% of the budget. EvoSynth uses `t1_iters = max(3, int(0.03·budget))`, so Tier 2 gets about 5 / 13 iterations.
- **Isolated runs.** GA, PSO, DE and CMA-ES each run alone: own random population, no tiers, no sharing, no injection, the full budget, the same evaluator and seed policy. Each step asks for a batch of `max(5, min(10, pop//3))` candidates.
- **Passive scoring.** Composite scores are relative, so the four isolated runs are scored *together* at every 10% of the budget (and at the mark) with the controller's own `CompositeScoringEngine` and UCB1 bonus. Nothing is decided from these scores; they show what the bandit would have measured.
- **EvoSynth.** One run per tier split in `--splits` (default `stratified`; `stratified,random,elite` is the split ablation). Its diversity, composite and UCB values come from the controller's `scoring_history` (the highest-UCB island at the last scoring call; diversity averaged over its islands).
- **Resume.** Each isolated optimizer's full state (optimizer object with its particles, targets or distribution, generators, every evaluated individual) is pickled every 10 evaluations under `checkpoints/`; an interrupted run continues exactly. A completed EvoSynth run is stored as a whole.
- **Outputs:** `summary.txt` (both marks, decisions, a conclusion generated from the numbers), `individual_runs/<SETUP>_<method>.txt`, `isolated_population.csv`, `population[_<split>].csv`, and `result.json` (every method's scores, diversity, composite, UCB, curve at the marks, best configuration; EvoSynth's decision counts).

## E5 — Vision NAS (`evosynth nas`)

- **Goal:** show that the engine is not limited to tabular data.
- **Setup:** `get_image_nas_search_space()` (7-D), `ImageCNNEvaluator(epochs=2, batch_size=64)`, budget 160, pop 40, `t1_iters = 3`, `k = 2` (`[experiments.nas]`), on Fashion-MNIST: 10,000 training and 2,500 validation images from the official training set.
- **Output:** the best CNN topology and its validation accuracy in `result.json`.

## E6 — Speed-up (`evosynth speedup`)

- **Question:** how much do parallel workers and early stopping actually save? (The v1 paper's 11.5× came from a synthetic 50k × 25 dataset.)
- **Method:** the same `configurations` (40) random configurations are evaluated four times: sequential with and without early stopping, and with `workers` threads (0 = all cores) with and without early stopping. Wall time, speed-up over the sequential no-early-stopping reference and mean CV score are reported (early stopping changes scores slightly).

## E7 — Surrogate benchmark (`evosynth bench`, v3)

- **Question:** across many tasks and seeds, how does EvoSynth compare in accuracy and compute with its own optimizers alone and with standard tuners? This is the paper's main evidence.
- **Problems:** the 12 YAHPO tasks of `settings/benchmarks.toml`, with the noise model of [05](05-search-space-and-evaluators.md) §3.3. 500 evaluations per run, seeds 0–4.
- **Methods** (`--methods`): `evosynth` (preset `search_full`, settings changed with `--set`, named with `--variant`), `ga`, `pso`, `de`, `cmaes` (one optimizer alone), `random`, `optuna_tpe`, `ng_ngopt`, `ng_de`, `ng_pso`, `ng_cma`. Every method goes through the same `[selection]` strategy.
- **Speed:** one evaluation takes 1.6–3 ms, so a run takes 1.5–55 s; the 210 runs of the pilot took 7 minutes. Runs are spread over worker processes (`[benchmarks] workers`); each run is single-threaded.
- **Outputs** per run: `manifest.json`, `run.log`, `result.json` (the selected configuration's test score, the raw best's test score, overtuning, total compute, the incumbent trajectory) and `trajectory.csv` (every evaluation: search score, noise-free test score, cost). A completed run folder is skipped.

```
.venv/Scripts/python -m evosynth bench                                    # every task × method × seed
.venv/Scripts/python -m evosynth bench --tasks super_14 --methods evosynth,de --seeds 0,1
.venv/Scripts/python -m evosynth bench --methods evosynth --variant cost --set bandit.reward=composite_per_cost
```

## Summary tables (`evosynth summary`)

Reads every completed run and writes `results/summary/`: `main_table` (held-out test score per dataset and method, mean ± std over seeds, latency and model size), `ablation_table` (score at the mark and at the full budget, and how often EvoSynth beat the best isolated optimizer), `nas_table`, and `convergence/` (best-so-far curves averaged over seeds). Nothing is typed in by hand.

**Benchmark tables** (when `<results-dir>/bench/` exists; `experiments/stats.py`):

| File | Contents |
|---|---|
| `bench_table.md / .csv` | Per method: mean rank, mean normalised and mean test score, overtuning, runs reaching the easy and hard targets with median evaluations and compute (descriptive only, see below), total compute, win/tie/loss and Holm-corrected Wilcoxon p of every EvoSynth variant against every method |
| `bench_compute.md / .csv` | Compute compared **task by task** (added in Phase 8): total compute per run and ERT to the easy and hard targets, as the geometric-mean ratio of each EvoSynth variant to each method, tasks where it needs less / more, Wilcoxon p on the log ratios with Holm correction |
| `bench_tests.md` | Friedman test, Nemenyi critical difference, gap closed to the per-task oracle, the targets per task, and every definition |
| `bench_per_task.md / .csv` | Seed mean ± std per task and method |
| `bench_ablation.md / .csv` | Every `<method>__<variant>` against its own default, paired per task, with a per-task compute ratio |
| `bench_cd.png`, `bench_anytime.png / .csv` | Critical-difference diagram; normalised incumbent score against evaluations |

**Definitions.**
- **Easy target:** random search's mean final test score on the task. **Hard target:** the median over all methods of their mean final test score.
- **ERT** (expected running time, from the COCO platform): the compute spent by all seeds until the target, counting a run that never reaches it with its whole budget, divided by the number of seeds that reached it.
- **Why per task.** Compute differs by orders of magnitude between tasks. Medians pooled over all tasks are dominated by the expensive ones and leave out runs that failed; the first v3 report drew a "2.5–4× less compute" claim from them that did not hold task by task ([08b](08b-results-v3.md), step 9b).

## Before / after (`evosynth compare`)

Reads the completed runs of two folders (default `results/` and `results_v3/`) with the same code as `evosynth summary` and writes `results_v3/comparison/`: `comparison.md / .csv` (per dataset and method: test score, search time, latency and model size, before and after) and `ranking.md` (where each EvoSynth variant ranks among all methods, before and after). Baselines that v3 did not re-run are carried over and marked.

---

## 8. `tools/run_experiments.py`, the experiment runner

```mermaid
flowchart TB
    START([run_experiments.py PLAN]) --> J{next job}
    J -->|"run folder completed"| SKIP[skip] --> J
    J -->|"not done"| RUN["evosynth ... (own run folder, run.log)"] --> LOG["append to results_v3/runner.log"] --> J
    J -->|"no jobs left"| SUM["evosynth summary"] --> END([results/summary/])
```

```
py -3.14 tools/run_experiments.py smoke            # run a plan
py -3.14 tools/run_experiments.py core --dry-run   # list its jobs and which are already done
```

| Plan | Seeds | Main comparison datasets | Also |
|---|---|---|---|
| `smoke` (the v2 run) | 42 | Covertype, Adult | CVGS-500 on Covertype, speed-up, NAS |
| `lean` | 42–44 | Covertype, HIGGS, Adult, Poker Hand | CVGS-500 with the split ablation, speed-up, NAS |
| `core` | 42–44 | all 7 tabular datasets | as `lean` |

**v3 plans** (default `--results-dir results_v3`; the benchmark plans and the real-data plans need the `.venv`):

| Plan | What | Runs |
|---|---|---|
| `v3-pilot` | 5 tasks × 3 seeds × 14 methods, before the main study (`--results-dir results_v3/pilot`) | 210 |
| `v3-main` | The main study: 12 tasks × seeds 0–4 × 18 methods (EvoSynth default, shared, rank, cost; the four optimizers alone; Nevergrad typed and array; Optuna; random) | 1,080 |
| `v3-ablation` | 20 one-factor changes of EvoSynth and 2 of random search, seeds 0–2, each with its default (`--results-dir results_v3/ablation`) | 828 |
| `v3-confirm` | Fresh seeds 5–9: EvoSynth default, random tier split, cost, cost with random tier split; decision rule fixed beforehand (`--results-dir results_v3/confirm`) | 240 |
| `v3-confirm-iso` | Fresh seeds 5–9: DE and PSO alone, for the compute replication (`--results-dir results_v3/confirm`) | 120 |
| `v3-real-before` | Poker Hand and HIGGS: the v2-equivalent main comparison (no v2 run existed for them) | — |
| `v3-real-after` | Covertype, Adult, Poker Hand, HIGGS: EvoSynth `cost`, `shared`, `nofe` (no feature engineering), `cost_seq` (cost-aware with one evaluation thread, for fair timing) and NGOpt | — |

The main comparison per dataset and seed is: EvoSynth (`--full`, 500 evaluations), Random Search (500), Optuna TPE (500), untuned defaults, and FLAML with the same wall time as that EvoSynth search. Every search uses `--subsample 10000`. A job whose run folder is already `completed` is skipped, so the runner can be stopped and restarted; progress goes to `results_v3/runner.log`, and `evosynth summary` runs at the end.

**Cost.** One evaluation takes about 1–9 s with 8 threads at 20,000 rows (MiniBooNE slowest, Poker Hand fastest); `smoke` took 4 hours on a 12-thread laptop (measured 2026-11-26: the Covertype ablation 61 min, Optuna on Covertype 52 min, Random Search on Covertype 45 min, NAS 15 min, everything else under 15 min each); `core` takes about 2–2.5 days. The full original plan (all datasets, 5 seeds, every budget and ablation) would take about 3 weeks on one laptop.

---

## Quiz

**1.** Name the six experiment commands and what each answers.
<details><summary>Answer</summary>run (one search + refit), scale (score vs budget), baselines (reference methods), ablation (each EA alone, tier splits), nas (non-tabular search), speedup (what parallelism and early stopping save).</details>

**2.** What four things do all tuned methods share so that their test scores are comparable?
<details><summary>Answer</summary>The same splits, the same evaluator (CV, early stopping, metric), the same confirm-before-select and the same refit.</details>

**3.** How should Random Search, Optuna and FLAML be budgeted against an EvoSynth run of 500 evaluations?
<details><summary>Answer</summary>Random Search and Optuna: 500 evaluations each; FLAML: the same wall-clock seconds as that EvoSynth search.</details>

**4.** In the ablation, why are the isolated runs scored together rather than separately?
<details><summary>Answer</summary>Composite scores are min-max normalised across islands; one island alone would always tie. Scoring the four together reproduces what the controller would measure.</details>

**5.** Where do EvoSynth's diversity, composite and UCB in the ablation come from now?
<details><summary>Answer</summary>From the controller's own `scoring_history` (no constants).</details>

**6.** What does `--splits stratified,random,elite` add to an ablation?
<details><summary>Answer</summary>Two extra EvoSynth runs with the random and elite tier splits: the split ablation.</details>

**7.** An ablation is interrupted half-way through PSO. What happens when you re-run the command?
<details><summary>Answer</summary>Completed parts are skipped and PSO resumes from its last checkpoint with its full state (particles, generators), producing the same results as an uninterrupted run.</details>

**8.** Which plan produced the v2 results, and why not the full plan?
<details><summary>Answer</summary>The `smoke` plan (seed 42, Covertype and Adult, ablation, speed-up, NAS); the full plan would take about three weeks on one laptop.</details>

**9.** What does `evosynth summary` produce, and from what?
<details><summary>Answer</summary>Mean ± std tables (main, ablation, NAS) and convergence curves in results/summary/, from every completed run folder.</details>

**10.** Why does Random Search take about three times longer than EvoSynth for the same 500 evaluations?
<details><summary>Answer</summary>It evaluates one configuration at a time; EvoSynth evaluates batches in parallel threads.</details>

**11.** Where do new results go, and why can `results/` not be overwritten?
<details><summary>Answer</summary>To `results_v3/` (the default `--results-dir`). `results/` holds the v2 runs published on Zenodo; `results/FROZEN.md` makes every command refuse to write there.</details>

**12.** What does a benchmark run record that a real-data run cannot?
<details><summary>Answer</summary>The noise-free test score of every evaluated configuration, so the overtuning of the final pick and the evaluations and compute to reach a target can be measured exactly.</details>

**13.** Why does `bench_compute.md` compare compute per task instead of using the medians in `bench_table.md`?
<details><summary>Answer</summary>Compute differs by orders of magnitude between tasks, so pooled medians are dominated by the expensive tasks and leave out runs that never reached the target. Per-task ratios with a geometric mean treat every task equally.</details>

**14.** Why was there a `cost_seq` variant on real data?
<details><summary>Answer</summary>To measure search time fairly: EvoSynth had evaluated with 8 threads and the baselines with 1. With one thread, EvoSynth's search time was in the middle of the four tuners, so there is no wall-clock win.</details>
