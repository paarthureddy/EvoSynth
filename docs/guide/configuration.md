# Configuration

Every tunable value in EvoSynth lives in the `settings/` folder. No Python file keeps its own copy of a setting, so changing a value there changes it everywhere.

## The settings folder

| File | Sections | What you tune there |
|---|---|---|
| `run.toml` | `[run]` | The search seed, the data seed, the number of evaluation threads |
| `engine.toml` | `[engine]`, `[shared]`, `[bandit]`, `[composite]`, `[safeguards]` | Budget, population, controller mode, tier sizes, checkpoint interval; shared-mode shares; the UCB1 constant and the reward; the composite weights and normalisation; swap margin, grace period, cooldown, injection, elite sharing |
| `optimizers.toml` | `[optimizers.ga]`, `.pso`, `.de`, `.cmaes`, `.nevergrad` | Each optimizer's constants; the Nevergrad parametrization |
| `search_spaces.toml` | `[search_space.tabular]`, `.nas`, `.toy` | Model families, feature-engineering strategies, every hyperparameter range |
| `evaluation.toml` | `[evaluation]`, `[selection]`, `[features]`, `[refit]`, `[inference]` | Cross-validation folds, early stopping, the LightGBM `min_child_weight`; the selection strategy; feature-engineering thresholds; refit and timing |
| `datasets.toml` | `[datasets.<name>]` | One section per dataset: source, metric, held-out test rows, search rows, refit rows |
| `benchmarks.toml` | `[benchmarks]`, `[benchmarks.noise]`, `[benchmarks.tasks]` | The surrogate benchmark: YAHPO data folder, budget, seeds, workers, noise σ, the 12 tasks |
| `telemetry.toml` | `[telemetry]` | Dashboard relay host, port and timeouts |
| `experiments.toml` | `[experiments.<name>]` | Presets for each command: `search_demo`, `search_full`, `scaling`, `ablation`, `baselines`, `nas`, `speedup` |

Inside each file, every setting has a comment saying what it controls, where it is used and its valid range. All of them are listed in the [Settings Reference](/reference/settings).

## How a value is chosen

Later sources win:

1. `settings/*.toml`;
2. the command's preset, for example `[experiments.search_demo]` for `evosynth run`;
3. command-line flags, for example `--budget 300`;
4. `--set` overrides, for example `--set bandit.c=0.2`.

```bash
evosynth run --budget 300 --set bandit.c=0.2 --set optimizers.pso.w=0.7
evosynth settings show engine                                  # one section, resolved
evosynth settings show --preset search_full --set engine.budget=600
```

Each run writes the fully resolved settings into its `manifest.json`, so every result can be traced to the exact values that produced it.

## Validation

Settings are checked when they are loaded (`src/evosynth/config.py`, `validate`). For example: the composite weights must sum to 1; percentages must lie in their ranges; each Tier 1 island needs at least `engine.min_island_size` (4) members, so `pop_size` must be at least 40; the budget must exceed the population; every dataset needs a known source, kind and metric. An invalid value stops the run with a message that names it.

A top-level section may be defined in one file only; defining it twice is an error.

## The settings you are most likely to change

| Setting | Default | What it does |
|---|---|---|
| `run.seed` | 42 | All search randomness. One seed reproduces a run exactly |
| `run.data_seed` | 42 | The dataset splits |
| `run.max_workers` | 0 | Evaluation threads; 0 means min(8, number of CPUs). Use 1 for a fair timing comparison |
| `engine.population_mode` | `islands` | `islands` (two tiers) or `shared` (one population) |
| `engine.budget` | 2000 | Evaluations per run (the presets set 200 or 500) |
| `engine.pop_size` | 100 | Initial population (the presets use 40) |
| `bandit.reward` | `composite` | `composite`, or `composite_per_cost` for the cost-aware reward |
| `bandit.c` | 0.1 | UCB1 exploration constant |
| `composite.normalisation` | `minmax` | `minmax` or `rank` |
| `selection.strategy` | `confirm_topk` | `raw`, `confirm_topk` or `confirm_in_budget` |
| `engine.tier_split` | `stratified` | How the initial population is split into islands: `stratified`, `random` or `elite` |
| `evaluation.cv_folds` | 2 | Folds of the search's cross-validation |

## Presets

| Preset | Command | Budget | Population | Tier 1 iterations | Checkpoint interval k |
|---|---|---|---|---|---|
| `search_demo` | `evosynth run` | 200 | 40 | 3 | 2 |
| `search_full` | `evosynth run --full`, `evosynth bench` | 500 | 40 | 5 | 3 |
| `scaling` | `evosynth scale --budget 300/500/1000` | as given | 40 | max(3, 0.03 × budget) | max(2, 0.02 × budget) |
| `ablation` | `evosynth ablation --setup CVGS-500/CVGS-1000` | 500 / 1000 | 40 | max(3, 0.03 × budget) | max(2, 0.02 × budget) |
| `nas` | `evosynth nas` | 160 | 40 | 3 | 2 |

With `engine.auto_k` on (the default), k is lowered automatically when Tier 2 would otherwise get fewer than two checkpoints.

## Named variants

`--variant NAME` names the run folder, so several configurations of the same command can sit side by side:

```bash
evosynth run --full --variant cost   --set bandit.reward=composite_per_cost
evosynth run --full --variant shared --set engine.population_mode=shared
```

They land in `results_v3/search/<dataset>/cost/seed_42/` and `.../shared/seed_42/`, and `evosynth summary` reports them as separate methods.
