# Quick Start

From a fresh clone to a tuned model, a live dashboard and a benchmark run. Full details are in [Installation](/guide/installation) and [Commands](/guide/commands).

## 1. Install

```bash
git clone https://github.com/paarthureddy/EvoSynth.git
cd EvoSynth
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -e ".[all]"
evosynth settings check          # validates the settings/ folder
```

If `evosynth` is not found, use `python -m evosynth` instead.

## 2. Tune a model

```bash
evosynth run
```

This runs the `search_demo` preset on Covertype: 200 evaluations, a population of 40, 3 Tier 1 iterations and a checkpoint every 2 Tier 2 iterations. The dataset (about 11 MB) is downloaded on first use into `.data/`.

What you will see:

1. **Steps 0–6** of the island-mode controller: the initial population, the tier split, the Tier 1 competition, a scoring table with each optimizer's composite and UCB score, the promotion, and the Tier 2 checkpoints with any swaps, rollbacks, injections and elite exchanges.
2. **Confirm before select:** the five best configurations re-scored with 5-fold CV.
3. **A summary box:** the selected configuration, its search score, its score on the held-out test rows, and the model's prediction latency and size.

Everything is saved in `results_v3/search/covertype/search_demo/seed_42/`:

| File | Contents |
|---|---|
| `manifest.json` | The command, every resolved setting, the git commit, package versions, timing |
| `result.json` | Scores, the selected configuration, the confirmation table, the refit and inference cost |
| `run.log` | Everything printed |
| `events.jsonl` | Every engine decision, the same stream the dashboard shows |
| `population.csv` | One row per evaluation |
| `model.pkl` | The refitted model |

## 3. Change something

Every setting can be overridden for one run with `--set`:

```bash
evosynth run --full --dataset adult                                  # 500 evaluations on Adult
evosynth run --set engine.population_mode=shared --variant shared    # shared-population mode
evosynth run --set bandit.reward=composite_per_cost --variant cost   # cost-aware reward
evosynth run --seed 7                                                # another seed
```

See [Configuration](/guide/configuration) for how settings are chosen.

## 4. Watch it live

```bash
evosynth serve                       # terminal 1: telemetry relay on :8000
cd dashboard && npm install && npm run dev   # terminal 2: dashboard on :5173
evosynth run                         # terminal 3
```

Open `http://localhost:5173` and watch the tiers, the best score per optimizer and every decision ([Dashboard](/dashboard/overview)).

## 5. Compare with baselines

```bash
evosynth baselines --test random --trials 200
evosynth baselines --test optuna --trials 200
evosynth summary
```

Random search and Optuna use the same evaluator, the same confirm-before-select and the same refit as EvoSynth, so the numbers are directly comparable.

## 6. Run the surrogate benchmark

The benchmark needs a second environment with YAHPO Gym and Nevergrad ([Installation](/guide/installation#benchmark-environment)). One run takes seconds:

```bash
.venv\Scripts\python -m evosynth bench --tasks super_14 --methods evosynth,de,pso --seeds 0
```

## 7. Use it from Python

```python
from evosynth.engine.shared import make_controller
from evosynth.evaluators.tabular import TabularEvaluator
from evosynth.search_spaces.tabular import get_tabular_search_space

space = get_tabular_search_space()
evaluator = TabularEvaluator("adult", subsample_size=10000)
best = make_controller(space, evaluator, budget=300, pop_size=40).run()
print(best.fitness, best.source_algorithm)
```

Next: [Architecture](/concepts/architecture), or [Custom Evaluator](/developer/custom-evaluator) to tune your own model.
