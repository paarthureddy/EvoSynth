# Run Folders and Files

Importing EvoSynth has no side effects. When a command starts a run, `RunContext` creates one folder for it:

```text
results_v3/<experiment>/<dataset>/<variant>/seed_<run.seed>/
```

For example `results_v3/search/covertype/search_full/seed_42/`. `--results-dir PATH` writes under another folder; `results/` holds the published v2 runs and is frozen, so nothing can write there.

## Files

| File | Contents |
|---|---|
| `manifest.json` | The command line, every resolved setting, git commit, branch and dirty flag, Python and package versions, start and end time, status (`running`, `completed`, `failed`, `interrupted`) |
| `result.json` | The run's final numbers (below) |
| `run.log` | Everything printed to the console |
| `events.jsonl` | Every engine event with a timestamp: the same stream the [dashboard](/dashboard/sse-protocol) receives, saved even when no dashboard is running |
| `population.csv` | One row per evaluation: `Eval_ID, Phase, Algorithm, Fitness` and the decoded hyperparameters (Phase = Init, T1 or T2) |
| `model.pkl` | The refitted model with its feature engineer and configuration |
| `checkpoint.json`, `checkpoints/` | Resume state (`scale`, `ablation`) |
| `trajectory.csv` | Benchmark runs only: every evaluation's search score, test score and cost ([Benchmark Problems](/reference/benchmarks)) |

A run folder whose manifest says `completed` is skipped by the experiment runner, so plans can be restarted.

## `result.json` of a search (`evosynth run`)

| Field | Meaning |
|---|---|
| `metric` | `accuracy` or `roc_auc` |
| `best_cv_score` | The best search score (2-fold CV) |
| `selected_cv_score`, `selected_config` | The configuration chosen by confirm-before-select and its confirmed (5-fold) score |
| `confirmation` | The five re-scored candidates |
| `winning_algorithm` | Which optimizer found the best configuration, e.g. `T2_PSO` |
| `failed_folds` | Folds whose model raised an error |
| `evals_used`, `search_seconds` | Budget used and search time |
| `refit` | `test_score`, `model_type`, `fe_strategy`, `train_rows`, `test_rows` and `inference` (latency per row, rows per second, model size) |
| `selection` | The strategy, and the raw best's refitted score next to the selected one |

## Events (`events.jsonl`)

| Type | Payload | When |
|---|---|---|
| `step` | `num`, `name` | The start of each of Steps 0–6 |
| `progress` | `evals`, `budget` | After each batch or iteration |
| `tier_state` | `T1`, `T2` | After the split, a promotion, a SWAP or a rollback |
| `metric` | `algo`, `accuracy` | An optimizer's best improves |
| `composite` | `algo`, `composite` (the UCB score), `diversity` | Every scoring table, once per island |
| `switch` | `action`, `algo`, `details` | `Promotion`, `Swap`, `Rollback`, `Injection`, `Elite Sharing`; `Shares` in shared mode |

## Summary folders

`evosynth summary --results-dir DIR` reads every completed run and writes `DIR/summary/`: real-data tables (`main_table`, `ablation_table`, `nas_table`, `convergence/`) and, when benchmark runs exist, the benchmark tables (`bench_table`, `bench_compute`, `bench_tests`, `bench_per_task`, `bench_ablation`) with the critical-difference diagram and anytime curves. Nothing in them is typed by hand. See [Reproducing the Results](/results/reproduce#what-the-tables-are).

## What is committed

Only `manifest.json`, `result.json` and the `summary/` folders are committed to git. Everything else except `model.pkl` is published in [EvoSynth-Bench](https://doi.org/10.5281/zenodo.24728489).
