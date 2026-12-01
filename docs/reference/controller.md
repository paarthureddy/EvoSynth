# Controllers

## `make_controller`

The recommended entry point. It returns the controller chosen by `[engine] population_mode`:

```python
from evosynth.engine.shared import make_controller

opt = make_controller(search_space, evaluator, budget=500, pop_size=40)
best = opt.run()                       # the best Individual
```

| `population_mode` | Returns |
|---|---|
| `islands` (default) | `DynamicOptimizer`, the [island mode](/concepts/island-mode) |
| `shared` | `SharedPopulationController`, the [shared-population mode](/concepts/shared-population) |

Every command builds its controller this way, so both modes share the budget, the evaluator interface, confirm-before-select, logging and the result fields.

## `DynamicOptimizer`

`src/evosynth/engine/controller.py`

```python
from evosynth.engine.controller import DynamicOptimizer

opt = DynamicOptimizer(
    search_space, evaluator,
    budget=None, pop_size=None, t1_iters=None, k_iters=None,
    swap_margin=None, stagnation_limit=None, elite_pct=None, inject_pct=None,
    max_workers=None, population_csv=None,
)
```

Every argument left as `None` is taken from the active settings:

| Parameter | Setting | Default | Meaning |
|---|---|---|---|
| `search_space` | — | required | A `ConfigSpace.ConfigurationSpace`; its keys define the dimension order |
| `evaluator` | — | required | Any object with `evaluate(individual) → float` (higher is better) |
| `budget` | `engine.budget` | 2000 | Total evaluations (the command presets use 200 or 500) |
| `pop_size` | `engine.pop_size` | 100 | Initial population N; at least 40, so each Tier 1 island has at least 4 members (the presets use 40) |
| `t1_iters` | `engine.t1_iters` | 30 | Tier 1 iterations |
| `k_iters` | `engine.k_iters` | 10 | Checkpoint interval; an upper bound when `engine.auto_k` is on |
| `swap_margin` | `safeguards.swap_margin` | 0.10 | UCB margin (absolute) needed for a SWAP |
| `stagnation_limit` | `safeguards.stagnation_limit` | 3 | Checkpoints without improvement before Tier 2 injection |
| `elite_pct` | `safeguards.elite_pct` | 0.20 | Share exchanged between the Tier 2 islands |
| `inject_pct` | `safeguards.t2_inject_pct` | 0.20 | Share replaced on Tier 2 stagnation |
| `max_workers` | `run.max_workers` | 0 → min(8, CPUs) | Evaluation threads |
| `population_csv` | — | `None` | If given, one CSV row per evaluation |

Other constants (bandit, composite weights, tier split, grace period, cooldown) are in `settings/engine.toml`; see the [Settings Reference](/reference/settings#engine).

### `run() → Individual`

Runs Steps 0–6: initial population, stratified tier split, Tier 1 competition, scoring and promotion, the Tier 2 loop with checkpoints (SWAP with grace period and rollback, injection on stagnation, pairwise elite sharing), and returns the best `Individual` (`vector`, `fitness`, `source_algorithm`, e.g. `T2_PSO`).

### Records kept after `run()`

| Attribute | Contents |
|---|---|
| `evaluated` | Every evaluated `Individual` (used by confirm-before-select) |
| `history` | One entry per evaluation: `eval_id`, `fitness`, `best_so_far`, `algo` |
| `scoring_history` | Every scoring call: each island's fitness, speed, efficiency, diversity, trend, composite and UCB score |
| `decisions` | Every promotion, SWAP, rollback, injection and elite exchange, with the evaluation count |
| `best_individual`, `evals_used`, `algo_evals` | The global best, evaluations used, evaluations per optimizer |

## `SharedPopulationController`

`src/evosynth/engine/shared.py`. A subclass of `DynamicOptimizer` that replaces islands and tiers with one shared population.

```python
from evosynth.engine.shared import SharedPopulationController

opt = SharedPopulationController(search_space, evaluator, budget=500, pop_size=40)
```

It accepts `budget`, `pop_size`, `max_workers` and `population_csv`; tier arguments are accepted and ignored, so callers can pass the same arguments to either controller. `[shared] min_share` (0.1) and `reward_memory` (0.5) come from the settings. It keeps the same records, named `S_GA`, `S_PSO`, `S_DE` and `S_CMAES`, plus:

| Attribute | Contents |
|---|---|
| `shares_history` | Every generation's shares, survival rates and bandit scores |

## Helper classes

| Class | File | Role |
|---|---|---|
| `UCB1Bandit` | `engine/bandit.py` | `score(algo, reward, n_algo, n_total)`, `bonus(...)`, `rank(scores)`; makes every ranking decision |
| `CompositeScoringEngine` | `engine/scoring.py` | `calculate_scores({island: metrics})`: normalised weighted sum of the five signals |
| `TierManager` | `engine/tiers.py` | The stratified, random or elite split; `share_elites(a, b, pct)` for pairwise exchange |

## Using it with settings

```python
from evosynth.config import load_config, set_settings
set_settings(load_config(overrides=["bandit.reward=composite_per_cost", "engine.population_mode=shared"]))
```

Used this way, nothing is written to disk. Wrap the code in `evosynth.experiments.run_context.RunContext(...)` to get a run folder with `manifest.json`, `run.log` and `events.jsonl`.
