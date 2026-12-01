# 02 — Architecture

## 1. Repository layout

```
EvoSynth/
├── pyproject.toml               # Package `evosynth` (src layout), pinned dependencies, extras, `evosynth` command
├── requirements.txt             # `-e .[all]`
├── README.md / CONTRIBUTING.md / LICENSE (MIT)
├── settings/                    # ── EVERY TUNABLE VALUE ── (TOML, merged into one set of settings)
│   ├── README.md                # Index: which file holds what, rules, how a value is chosen
│   ├── run.toml                 # [run] seed, data_seed, max_workers
│   ├── engine.toml              # [engine] (incl. population_mode) [shared] [bandit] (incl. reward) [composite] (incl. normalisation) [safeguards]
│   ├── optimizers.toml          # [optimizers.ga|pso|de|cmaes|nevergrad]
│   ├── search_spaces.toml       # [search_space.tabular|nas|toy]
│   ├── evaluation.toml          # [evaluation] (incl. lgbm_min_child_weight) [selection] (incl. strategy) [features] [refit] [inference]
│   ├── datasets.toml            # [datasets.<name>]
│   ├── benchmarks.toml          # [benchmarks] the 12 YAHPO tasks, budget, seeds, workers; [benchmarks.noise] σ (v3)
│   ├── telemetry.toml           # [telemetry]
│   └── experiments.toml         # [experiments.search_demo|search_full|scaling|ablation|baselines|nas|speedup]
├── src/evosynth/                # ── THE FRAMEWORK ──
│   ├── __main__.py / cli.py     # `evosynth <command>` (= `python -m evosynth`)
│   ├── config.py                # read_settings, load_config (preset + overrides), validate, get/set_settings
│   ├── paths.py                 # PROJECT_ROOT, DATA_DIR (.data/), RESULTS_DIR (results/, frozen), RESULTS_V3_DIR, assert_writable
│   ├── seeding.py               # run_seed / data_seed, stream(*names): one independent generator per component
│   ├── core/
│   │   ├── individual.py        # Individual(vector, fitness, source_algorithm)
│   │   └── decoding.py          # decode_vector_to_dict(vector, space)
│   ├── search_spaces/           # tabular.py (8-D), nas.py (7-D), toy.py (4-D), built from settings
│   ├── datasets/                # registry.py (spec, load, partition), loaders.py (sklearn / OpenML / torchvision → .data/), splits.py (test first)
│   ├── features/generic.py      # GenericFeatureEngineer: none / stats / interactions
│   ├── models/
│   │   ├── factory.py           # build_model (search / refit), build_default_model, fit_model (early stopping, relabelling)
│   │   ├── refit.py             # refit_split, refit_and_score: the one refit for every tuned method
│   │   ├── metrics.py           # score(model, X, y, metric): accuracy / balanced_accuracy / roc_auc
│   │   ├── inference.py         # measure(model, X): latency per row, rows/s, model size
│   │   └── cnn.py               # DynamicCNN
│   ├── benchmarks/              # v3 surrogate benchmark: base.py (BenchmarkProblem, noise model, trace), yahpo.py (YAHPO rbv2 wrapper), registry.py (tasks)
│   ├── evaluators/
│   │   ├── tabular.py           # TabularEvaluator(dataset, subsample_size)
│   │   ├── image.py             # ImageCNNEvaluator (PyTorch NAS)
│   │   └── toy.py               # DummyObjectiveFunction (fast test function)
│   ├── engine/
│   │   ├── controller.py        # DynamicOptimizer: the island-mode meta-optimization loop (incl. the cost-aware reward)
│   │   ├── shared.py            # SharedPopulationController (AMALGAM-style shared mode); make_controller picks the mode
│   │   ├── scoring.py           # CompositeScoringEngine (5 weighted metrics, min-max or rank normalised)
│   │   ├── bandit.py            # UCB1Bandit: scores and ranks the families (promotion, SWAP)
│   │   └── tiers.py             # TierManager: stratified / random / elite split, pairwise elite sharing
│   ├── optimizers/              # base.py (ask / tell / inject, own rng), ga.py, pso.py, de.py, cmaes.py; external.py (Nevergrad baselines, v3)
│   ├── telemetry/
│   │   ├── reporter.py          # EventReporter: events.jsonl + optional POST to the server
│   │   ├── run_logger.py        # stdout mirror (run.log), PopulationLogger (population.csv)
│   │   └── server.py            # FastAPI SSE relay (/event, /stream)
│   └── experiments/
│       ├── run_context.py       # RunContext: one folder per run, manifest.json / result.json
│       ├── checkpointing.py     # atomic JSON / pickle writes
│       ├── search.py            # `evosynth run`
│       ├── scaling.py           # `evosynth scale`
│       ├── ablation.py          # `evosynth ablation`
│       ├── baselines.py         # `evosynth baselines`
│       ├── selection.py         # confirm before select: raw / confirm_topk / confirm_in_budget
│       ├── bench.py             # `evosynth bench`: surrogate benchmark runs (v3)
│       ├── stats.py             # benchmark statistics: ranks, Friedman, Nemenyi, Wilcoxon + Holm, ERT, per-task compute (v3)
│       ├── compare.py           # `evosynth compare`: before / after tables (v3)
│       ├── summary.py           # `evosynth summary`: tables over seeds, convergence curves
│       ├── speedup.py           # `evosynth speedup`
│       └── nas.py               # `evosynth nas`
├── tools/run_experiments.py     # Experiment plans (smoke / lean / core; v3-pilot / main / ablation / confirm / confirm-iso / real-before / real-after), resumable
├── tools/calibrate_noise.py     # Measures the benchmark noise σ on the real datasets (v3)
├── tools/screen_tasks.py        # Screens benchmark tasks (drops saturated ones) (v3)
├── tools/make_results_v3_chapter.py  # Generates handbook chapter 08b from results_v3/
├── tools/export_splits.py       # Exports the exact dataset splits (EvoSynth-Bench release)
├── tools/export_bench_release.py  # Copies results_v3/ into an EvoSynth-Bench release (no model.pkl, no local paths)
├── tools/make_settings_reference.py  # Generates the docs site's settings reference from the comments in settings/*.toml
├── tools/sync_docs_site.py      # Copies the docs/ pages into evosynth-docs/ (base path and logo swapped)
├── results/                     # v2 runs, frozen (FROZEN.md); archive/ holds the v1 panel-review results
├── results_v3/                  # v3 runs (default --results-dir): bench/, search/, baselines/, summary/, ablation/, confirm/, comparison/, REPORT.md
├── dashboard/                   # React 19 + Vite 8 + Tailwind 4 live dashboard (src/App.jsx)
├── docs/                        # VitePress documentation site
│   ├── guide/ concepts/ algorithms/ results/ reference/ dashboard/ developer/ research/  (site pages)
│   ├── reference/settings.md    # generated by tools/make_settings_reference.py
│   └── public/                  # logo.png, favicon.png, arch_v3.png (architecture), arch.png (v2)
├── paper/                       # paper.tex, report.tex, slides.tex, figures/ (arch.pdf, arch.drawio, bench_*.png), links.md
├── handbook/                    # This handbook (full and faculty HTML editions; not part of the docs site)
├── evosynth-docs/                # Clone of the separate repository EVOSYNTH-2027/evosynth-docs: the live documentation site, deployed to GitHub Pages by its own .github/workflows/deploy.yml (git-ignored here)
├── .venv/                       # Python 3.14 environment with the benchmark extras: yahpo-gym, onnxruntime, nevergrad (git-ignored)
└── .data/                       # Downloaded datasets and the YAHPO surrogate data (yahpo/) (git-ignored)
```

**Installation.** `pip install -e ".[all]"` installs the package in editable mode and the `evosynth` command. There are no root scripts: every experiment is a sub-command (see [12-setup-and-usage.md](12-setup-and-usage.md)).

## 2. Module dependency graph

```
cli.py ──► config (load settings) ──► experiments/<command>.py
                                          ├──► run_context.RunContext ──► telemetry.reporter / run_logger
                                          ├──► search_spaces.* ──► ConfigSpace
                                          ├──► evaluators.* ──► datasets / features / models ──► sklearn / xgboost / lightgbm / torch
                                          ├──► experiments.selection.confirm_best ──► evaluator.evaluate_config
                                          ├──► models.refit.refit_and_score ──► models.factory / metrics / inference
                                          └──► engine.controller.DynamicOptimizer
                                                     ├──► seeding.stream (one generator per component)
                                                     ├──► engine.tiers.TierManager (split, elite sharing)
                                                     ├──► engine.scoring.CompositeScoringEngine
                                                     ├──► engine.bandit.UCB1Bandit
                                                     ├──► optimizers.{ga,pso,de,cmaes} ──► optimizers.base.BaseOptimizer
                                                     │                                   └► cma (CMA-ES only)
                                                     ├──► core.individual / core.decoding
                                                     └──► telemetry.reporter.get_reporter() ──HTTP POST──► telemetry.server ──SSE──► dashboard
```

Every module reads its constants from the active settings (`evosynth.config.get_settings()`); no Python file holds its own copy of a tunable value.

The **evaluator contract** is duck-typed: any object with a `.space` (a ConfigSpace) and `.evaluate(individual) -> float` (higher is better, conventionally 0–100) works.

The **optimizer contract** is also small:
- `ask(n) -> list[np.ndarray]`
- `tell(list[Individual])`
- `inject(list[Individual])`
- `.population` (a list of Individuals, best first)
- `.pop_size`, and `.rng` (its own seeded generator)

## 3. Runtime data flow, one run

```mermaid
sequenceDiagram
    participant U as You
    participant CLI as evosynth (cli.py)
    participant RC as RunContext
    participant EV as TabularEvaluator
    participant DO as DynamicOptimizer
    participant OPT as GA / PSO / DE / CMA-ES
    U->>CLI: evosynth run --full
    CLI->>CLI: load and validate settings
    CLI->>RC: open run folder (manifest, run.log, seeds)
    RC->>EV: load dataset, partition, search rows
    RC->>DO: run()
    loop until the budget is used
        DO->>OPT: ask(n)
        OPT-->>DO: n vectors
        DO->>EV: evaluate (parallel threads)
        EV-->>DO: scores
        DO->>OPT: tell(scored individuals)
        DO->>DO: score islands, promote, SWAP, inject, share
    end
    DO-->>RC: evaluated individuals, best
    RC->>EV: confirm top 5 (5-fold)
    RC->>RC: refit on train rows, test score, inference
    RC-->>U: result.json, manifest status completed
```

A step-by-step, animated version with failure branches is in [run-walkthrough.html](run-walkthrough.html).

```
evosynth run  (cli.cmd_run)
  │ settings = load_config(preset, flags, --set)   # settings/*.toml → preset → flags → --set
  │ with RunContext("search", dataset, variant):   # creates the run folder, manifest.json, run.log
  │   space = get_tabular_search_space(...)        # ConfigSpace, d dims
  │   evaluator = TabularEvaluator(dataset, n)     # loads the dataset's search rows once (test rows held out)
  │   opt = DynamicOptimizer(space, evaluator, population_csv=...)   # budget etc. from [engine]
  ▼
opt.run()
  STEP 0  print config; emit step 0
  STEP 1  for chunks of size 2·max_workers: random vectors → _evaluate_batch('Init')
  STEP 2  TierManager(split="stratified"): 40% → 4 Tier 1 islands, 60% → 2 reserve groups; k sized (auto_k)
  STEP 3  for i in 1..t1_iters:
             for each algo: inds = _evaluate_batch(opt.ask(island), 'T1_algo'); opt.tell(inds)
             every k: composite → island without improvement: inject 50% random (optimizer.inject)
  STEP 4  composite + UCB1Bandit over T1 → rank → top2 → build T2 optimizers (T1 island + one reserve group each)
  STEP 5  while evals_used < budget:
             each T2 and T1 optimizer: ask(pop_size) → evaluate → tell
             grace-period bookkeeping (rollback if failed)
             every k: score all (scoring_history) → maybe SWAP → stagnation injection → pairwise elite sharing
  STEP 6  print totals, winning algo tag, decoded best hyperparameters; return best Individual
  ▼
experiment (search / scaling)
  confirm_best: top 5 distinct configs re-scored with 5-fold CV → selected config
  refit_and_score: GenericFeatureEngineer (fit on train) → build model → fit on train rows
                   (boosted: early stop on a train slice) → score test rows → measure inference → model.pkl
  run.write_result({...})                          # result.json
```

### `_evaluate_batch(vectors, algo_name)`, the single path to an evaluation

1. Truncate `vectors` to the remaining budget (`budget − evals_used`). The budget can never be exceeded.
2. Wrap each vector in an `Individual`, call `evaluator.evaluate`, and set its fitness and `source_algorithm`. This runs in a `ThreadPoolExecutor` with `min(max_workers, len(vectors))` workers, where `max_workers` comes from `run.max_workers` (0 = `min(8, os.cpu_count())`).
3. For each result, in order:
   - increment `evals_used` and that algorithm's `algo_evals`;
   - append a row to `population.csv` (when a path was given);
   - update the per-algorithm best and emit a `metric` event when it improves;
   - update the global `best_individual`;
   - append to `history` (`eval_id`, `fitness`, `best_so_far`, `algo`).

## 4. Files written by a run

Importing any `evosynth` module has **no side effects**. Everything is set up by `RunContext` when a command starts a run, in one folder per run:

`results_v3/<experiment>/<dataset>/<variant>/seed_<run.seed>/` (`--results-dir` to change; `results/` is frozen)

| File | Contents |
|---|---|
| `manifest.json` | Command line, every resolved setting, git commit/branch/dirty flag, Python and library versions, start/end time, status (`running` / `completed` / `failed` / `interrupted`) |
| `result.json` | The run's final numbers (metric, best and selected CV score, confirmation table, selected configuration, held-out test score, inference cost, failed folds, …) |
| `run.log` | Everything printed to the console (UTF-8). `sys.stdout` is replaced by `LoggerWriter` for the duration of the run |
| `events.jsonl` | Every engine event (`step`, `progress`, `tier_state`, `metric`, `composite`, `switch`) with a timestamp — the same stream the dashboard receives, saved even when the server is not running |
| `population.csv` | One row per evaluation: `Eval_ID,Phase,Algorithm,Fitness,<hyperparameters...>` (Phase = Init / T1 / T2) |
| `model.pkl` | The refitted model, its feature engineer and configuration (search, scaling, Random Search, Optuna) |
| `checkpoint.json`, `checkpoints/` | Resume state (scaling, ablation; the ablation saves each optimizer's full state) |

Only `manifest.json`, `result.json` and `summary/` folders are committed to git. Experiment-specific outputs are listed in [07-experiments.md](07-experiments.md).

**Telemetry.** On first use (`get_reporter()`, or when a run starts) an `EventReporter` tries `GET http://localhost:8000/docs` with a 0.5 s timeout; live telemetry is enabled if that succeeds. If the server is not up yet, the reporter re-probes every `telemetry.reprobe_seconds` (10 s) in the background, so the dashboard can also be started after a run has begun.

## 5. Concurrency model

- **Evaluation parallelism.** Each batch is evaluated with threads. XGBoost, LightGBM and sklearn release the GIL inside native training code, so threads give real parallelism. Each model uses `n_jobs = evaluation.model_n_jobs` (1) to avoid oversubscription. Final refits use `refit.model_n_jobs` (-1).
- **Telemetry.** Each `emit` appends to `events.jsonl` under a lock and starts a daemon thread that POSTs with a 1 s timeout and ignores failures, so telemetry never blocks or crashes the optimizer.
- **Optimizers.** They are single-threaded. `ask` and `tell` run on the main thread, between parallel evaluation batches.

## 6. Configuration surface

`DynamicOptimizer(search_space, evaluator, budget=None, pop_size=None, t1_iters=None, k_iters=None, swap_margin=None, stagnation_limit=None, elite_pct=None, inject_pct=None, max_workers=None, population_csv=None)`

Every argument left as `None` is taken from the settings:

| Parameter | Setting | Default | Meaning |
|---|---|---|---|
| `search_space` | — | — | ConfigSpace object; its keys define dimension order |
| `evaluator` | — | — | Object with `.evaluate(ind)` |
| `budget` | `engine.budget` | 2000 | Total evaluations |
| `pop_size` | `engine.pop_size` | 100 | Initial population N (≥ 40 so each Tier 1 island has ≥ `engine.min_island_size` = 4) |
| `t1_iters` | `engine.t1_iters` | 30 | Tier 1 tournament iterations |
| `k_iters` | `engine.k_iters` | 10 | Checkpoint interval k (upper bound when `engine.auto_k`) |
| `swap_margin` | `safeguards.swap_margin` | 0.10 | Additive UCB margin needed for a SWAP |
| `stagnation_limit` | `safeguards.stagnation_limit` | 3 | Consecutive checkpoints without improvement before T2 injection |
| `elite_pct` | `safeguards.elite_pct` | 0.20 | Fraction shared between T2 islands |
| `inject_pct` | `safeguards.t2_inject_pct` | 0.20 | Fraction replaced on T2 stagnation |
| `max_workers` | `run.max_workers` | 0 → `min(8, cpu_count)` | Evaluation threads |
| `population_csv` | — | `None` | Where to write one row per evaluation |

Further constants, all in `settings/engine.toml`:

| Constant | Setting | Value |
|---|---|---|
| Exploration coefficient `c` | `bandit.c` | 0.1 |
| Tier 1 share | `engine.t1_fraction` | 0.4 |
| Number of top optimizers promoted | `engine.n_promoted` | 2 |
| T1 injection fraction | `safeguards.t1_inject_pct` | 0.50 |
| Grace period | `safeguards.grace_iters` | 5 iterations |
| Cooldown | `safeguards.cooldown_multiplier` | 2 → `2·k` |
| Composite weights | `composite.*` | 0.30 / 0.25 / 0.15 / 0.15 / 0.15 |
| Trend window | `composite.trend_window` | 3 scoring calls |
| Tier split method | `engine.tier_split` | `stratified` (also `random`, `elite`) |
| Controller mode (v3) | `engine.population_mode` | `islands` (also `shared`) |
| Shared mode: minimum share, reward memory (v3) | `shared.min_share`, `shared.reward_memory` | 0.1, 0.5 |
| Bandit reward (v3) | `bandit.reward` | `composite` (also `composite_per_cost`, the configuration the paper reports) |
| Normalisation (v3) | `composite.normalisation` | `minmax` (also `rank`) |
| Final selection (v3) | `selection.strategy` | `confirm_topk` (also `raw`, `confirm_in_budget`) |
| Automatic k | `engine.auto_k`, `engine.min_t2_checkpoints` | on, ≥ 2 Tier 2 checkpoints |

The commands apply presets on top (e.g. `evosynth run` uses `[experiments.search_demo]`: budget 200, pop 40, t1 3, k 2; `--full` uses budget 500). Settings are validated when loaded (`config.validate`).

---

## Quiz

**1.** Which folder holds every tunable value, and how are its files combined?
<details><summary>Answer</summary>`settings/`; every `*.toml` file is merged into one set of settings, and a top-level section may be defined in only one file.</details>

**2.** In what order is a setting's value resolved?
<details><summary>Answer</summary>settings/*.toml → the command's preset → command-line flags → `--set` overrides (later wins).</details>

**3.** Name the module that creates one independent random generator per component, and why it matters.
<details><summary>Answer</summary>`src/evosynth/seeding.py` (`stream(*names)`); it makes a run reproducible from `run.seed` regardless of thread timing, and draws in one component never shift another's numbers.</details>

**4.** List the files a search run writes to its run folder.
<details><summary>Answer</summary>`manifest.json`, `result.json`, `run.log`, `events.jsonl`, `population.csv` and `model.pkl` (plus checkpoints for scaling and ablation).</details>

**5.** Which two files from results are committed to git?
<details><summary>Answer</summary>`manifest.json` and `result.json` (plus `summary/` folders); logs, CSVs and models are not.</details>

**6.** What is the single path through which every evaluation passes, and name two things it guarantees.
<details><summary>Answer</summary>`_evaluate_batch`: the budget is never exceeded (requests are truncated), and every evaluation is counted, logged to population.csv and compared with the global best.</details>

**7.** Why are evaluations run in threads rather than processes, and is the speed-up real?
<details><summary>Answer</summary>XGBoost, LightGBM and scikit-learn release the GIL in native training code, so threads run truly in parallel while sharing the loaded data.</details>

**8.** What does `engine.auto_k` do?
<details><summary>Answer</summary>Lowers the checkpoint interval k so that Tier 2 reaches at least `min_t2_checkpoints` (2) checkpoints within the budget.</details>

**9.** Can the dashboard be started after a run has begun? Why?
<details><summary>Answer</summary>Yes; the EventReporter re-probes the server every 10 s while it is unreachable, and all events are also saved to `events.jsonl`.</details>

**10.** Which module holds the one refit used by every tuned method?
<details><summary>Answer</summary>`src/evosynth/models/refit.py` (`refit_and_score`).</details>
