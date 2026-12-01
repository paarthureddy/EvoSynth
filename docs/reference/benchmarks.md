# Benchmark Problems

The surrogate benchmark lives in `src/evosynth/benchmarks/`. A benchmark problem stands in for `TabularEvaluator` with the same two methods, so the engine, the isolated optimizers and every baseline run on it unchanged. It needs the [benchmark environment](/guide/installation#benchmark-environment).

## `BenchmarkProblem` (`base.py`)

```python
from evosynth.benchmarks.registry import make_problem, tasks

print(tasks())                              # {task: (scenario, instance)} from settings/benchmarks.toml
problem = make_problem("super_14", seed=0)  # a YahpoProblem with the calibrated noise
score = problem.evaluate(individual)        # search score: test score + noise (2-fold)
conf = problem.evaluate_config(params, folds=5)   # confirmation score: less noise
true = problem.test_score(params)           # noise-free surrogate prediction
```

| Member | Meaning |
|---|---|
| `space` | The task's ConfigSpace (conditional for `rbv2_super`) |
| `evaluate(individual)` | Decode the vector, predict with the surrogate, add the 2-fold noise; returns the search score in % |
| `evaluate_config(params, folds)` | The same with the noise for `folds`-fold CV (σ · √(2 / folds)); used by confirm-before-select |
| `test_score(params)` | The noise-free prediction, used as the test score |
| `trace` | One entry per search evaluation: evaluation number, search score, test score, cost |
| `confirm_trace` | The same for confirmation evaluations |
| `sigma`, `search_folds`, `seed` | The noise model's parameters |

**Noise.** The noise e for a configuration is drawn from N(0, σ<sub>k</sub>²) with σ<sub>k</sub> = σ · √(search_folds / k), and is fixed per seed, task, decoded configuration and k: evaluating the same configuration twice gives the same score, like the fixed folds of a real search.

**Cost.** Each evaluation records the surrogate's predicted training time (`timetrain`), the cost used by the cost-aware reward and every compute measure.

## `YahpoProblem` (`yahpo.py`)

Wraps one YAHPO Gym `rbv2` surrogate (scenario and OpenML instance), with the target metric `acc` (accuracy), full training size and 10 replications. It includes a small compatibility shim so yahpo-gym 1.0.2 works with numpy 2 and ConfigSpace 1.x, and keeps YAHPO's settings file in `.data/yahpo_config.yaml`.

## The tasks (`settings/benchmarks.toml`)

| Task | Scenario | Instance | Dimensions |
|---|---|---|---|
| `super_14`, `super_300`, `super_375`, `super_1475`, `super_1501`, `super_40975` | `rbv2_super` | 14, 300, 375, 1475, 1501, 40975 | 39 |
| `xgboost_1480`, `xgboost_40978`, `xgboost_40982` | `rbv2_xgboost` | 1480, 40978, 40982 | 15 |
| `ranger_31`, `ranger_334`, `ranger_41027` | `rbv2_ranger` | 31, 334, 41027 | 9 |

## The `bench` command

```bash
.venv\Scripts\python -m evosynth bench                                   # every task × method × seed
.venv\Scripts\python -m evosynth bench --tasks super_14 --methods evosynth,de --seeds 0,1
.venv\Scripts\python -m evosynth bench --methods evosynth --variant cost --set bandit.reward=composite_per_cost
```

| Method | What runs |
|---|---|
| `evosynth` | EvoSynth with the `search_full` preset; change settings with `--set`, name the variant with `--variant` |
| `ga`, `pso`, `de`, `cmaes` | One optimizer alone with the whole budget |
| `random`, `optuna_tpe` | Random search, Optuna TPE |
| `ng_ngopt`, `ng_de`, `ng_pso`, `ng_cma` | Nevergrad baselines |

Each run writes `results_v3/bench/<task>/<method>[__<variant>]/seed_<k>/` with `manifest.json`, `run.log`, `result.json` and `trajectory.csv`; a completed folder is skipped. Runs are spread over worker processes (`[benchmarks] workers`), each single-threaded.

### `result.json` fields

| Field | Meaning |
|---|---|
| `selected_test` | Noise-free test score of the selected configuration (the benchmark score) |
| `selected_score` | Its search or confirmation score |
| `best_test_evaluated` | The best noise-free score among all evaluated configurations |
| `overtuning`, `relative_overtuning` | How far the selected configuration's test score falls short of the best incumbent's, in points and as a share of the run's improvement over its first incumbent |
| `raw_selected_test` | Test score of the raw best (before confirmation) |
| `total_cost`, `confirm_cost` | Compute of the search and of the confirmation |
| `incumbents` | The best-so-far trajectory: evaluation, search score, test score, cumulative cost |
| `selected_search_rank` | Rank, by search score, of the candidate chosen by confirmation (1 = the raw best) |
| `evals_used`, `reserved_evals`, `selection_strategy` | Budget and selection details |

### `trajectory.csv`

One row per evaluation: `eval`, `score` (search score), `test` (noise-free) and `cost`.
