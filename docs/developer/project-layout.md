# Project Layout

```text
EvoSynth/
├── pyproject.toml            package `evosynth` (src layout), pinned dependencies, extras, the `evosynth` command
├── settings/                 every tunable value, in TOML (see Configuration)
├── src/evosynth/
│   ├── cli.py, __main__.py   `evosynth <command>` (= `python -m evosynth`)
│   ├── config.py             read, merge, validate settings; presets and --set overrides
│   ├── paths.py              project paths; results/ (frozen) and results_v3/ (default)
│   ├── seeding.py            one independent random generator per component, from run.seed
│   ├── core/                 Individual, decode_vector_to_dict
│   ├── search_spaces/        tabular (8-D), nas (7-D), toy (4-D)
│   ├── datasets/             registry, loaders (scikit-learn / OpenML / torchvision → .data/), splits
│   ├── features/             GenericFeatureEngineer (none / stats / interactions)
│   ├── models/               factory (search and refit models), refit, metrics, inference timing, CNN
│   ├── evaluators/           TabularEvaluator, ImageCNNEvaluator, DummyObjectiveFunction
│   ├── benchmarks/           BenchmarkProblem (noise model, trace), YAHPO wrapper, task registry
│   ├── engine/               DynamicOptimizer, SharedPopulationController + make_controller,
│   │                         UCB1Bandit, CompositeScoringEngine, TierManager
│   ├── optimizers/           BaseOptimizer, GA, PSO, DE, CMA-ES; external.py (Nevergrad baselines)
│   ├── telemetry/            EventReporter, run logger, FastAPI relay
│   └── experiments/          one module per command; RunContext; selection; stats; summary; compare
├── tools/                    experiment runner (plans), noise calibration, task screening,
│                             release export, settings reference generator, handbook chapter generator
├── tests/                    pytest suite (145 tests)
├── results/                  v2 runs, frozen (published on Zenodo)
├── results_v3/               v3 runs (default output); summary/, ablation/, confirm/, REPORT.md
├── dashboard/                React + Vite + Tailwind live dashboard
├── docs/                     this site (VitePress); the master copy of the pages
├── paper/                    paper, report and slides (LaTeX), figures
└── handbook/                 the project handbook (not part of the site)
```

Folders that are git-ignored: `.data/` (datasets and YAHPO surrogate data), `.venv/` (benchmark environment), run outputs other than `manifest.json`, `result.json` and `summary/`.

## How the pieces depend on each other

```text
cli.py ──► config (settings) ──► experiments/<command>.py
                                     ├──► run_context.RunContext ──► telemetry
                                     ├──► search_spaces, evaluators ──► datasets, features, models
                                     ├──► engine.make_controller ──► DynamicOptimizer or SharedPopulationController
                                     │        ├──► UCB1Bandit, CompositeScoringEngine, TierManager
                                     │        ├──► optimizers (GA, PSO, DE, CMA-ES)
                                     │        └──► telemetry.reporter ──► events.jsonl, relay, dashboard
                                     ├──► experiments.selection (confirm before select)
                                     └──► models.refit (refit, test score, inference cost)
```

Every module reads its constants from `evosynth.config.get_settings()`; no file keeps its own copy of a setting. Importing any module has no side effects: run folders, logs and telemetry are set up by `RunContext` when a command starts.

## Commands and their modules

| Command | Module | Writes to |
|---|---|---|
| `evosynth run` | `experiments/search.py` | `results_v3/search/<dataset>/<variant>/seed_<k>/` |
| `evosynth scale` | `experiments/scaling.py` | `results_v3/scaling/…` |
| `evosynth baselines` | `experiments/baselines.py` | `results_v3/baselines/<dataset>/<baseline>/…` |
| `evosynth ablation` | `experiments/ablation.py` | `results_v3/ablation/…` |
| `evosynth bench` | `experiments/bench.py` | `results_v3/bench/<task>/<method>/…` |
| `evosynth nas` | `experiments/nas.py` | `results_v3/nas/…` |
| `evosynth speedup` | `experiments/speedup.py` | `results_v3/speedup/…` |
| `evosynth summary` | `experiments/summary.py`, `stats.py` | `<results-dir>/summary/` |
| `evosynth compare` | `experiments/compare.py` | `results_v3/comparison/` |
| `evosynth serve` | `telemetry/server.py` | — |

## Tools

| Tool | What it does |
|---|---|
| `tools/run_experiments.py PLAN` | Runs an experiment plan (for example `v3-main`), skipping completed runs |
| `tools/calibrate_noise.py` | Measures the benchmark noise σ on the real datasets |
| `tools/screen_tasks.py` | Screens benchmark tasks for saturation |
| `tools/export_splits.py` | Exports the exact dataset splits for EvoSynth-Bench |
| `tools/export_bench_release.py` | Copies `results_v3/` into an EvoSynth-Bench release (no models, no local paths) |
| `tools/make_settings_reference.py` | Generates this site's [Settings Reference](/reference/settings) from the TOML comments |
| `tools/sync_docs_site.py` | Copies these pages into the website repository |
| `tools/make_results_v3_chapter.py` | Generates the handbook's v3 results chapter from `results_v3/` |
