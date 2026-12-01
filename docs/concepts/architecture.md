# Architecture

EvoSynth has four parts: a search space with an evaluator, a portfolio controller, credit assignment, and selection of the final model.

![EvoSynth system architecture: search space and evaluation, the portfolio controller in island or shared-population mode, credit assignment with the UCB1 bandit, and selection and output](/arch_v3.png)

1. **Search space and evaluation.** Every configuration is a vector in [0,1]<sup>d</sup>. The evaluator decodes it, trains and scores the model, and returns a score and a cost. N random vectors form the initial population. ([Search Space and Encoding](/concepts/search-space), [Evaluation and Datasets](/concepts/evaluation))
2. **Portfolio controller.** GA, PSO, DE and CMA-ES run either as islands in two tiers, with promotion, swaps, rollback and elite exchange, or on one shared population. ([Island Mode](/concepts/island-mode), [Shared-Population Mode](/concepts/shared-population))
3. **Credit assignment.** Per-optimizer statistics give a composite reward, optionally divided by cost, and a UCB1 score decides the allocation. ([UCB1 Bandit](/concepts/bandit), [Composite Reward](/concepts/composite-reward))
4. **Selection and output.** The best candidates are confirmed with 5-fold cross-validation before the final pick, which is refitted once and scored once on held-out rows. ([Selection and Final Model](/concepts/selection))

## One run, end to end

```text
evosynth run
  │ load settings: settings/*.toml → command preset → flags → --set
  │ open a run folder: manifest.json, run.log, events.jsonl
  │ build the search space and the evaluator (search rows only; test rows held out)
  ▼
controller.run()                               make_controller picks islands or shared
  Step 0  print the search space and settings
  Step 1  evaluate N random vectors in parallel           ── the initial population
  Step 2  split it into 4 Tier 1 islands + 2 reserve groups (stratified by rank)
  Step 3  Tier 1: each optimizer runs on its island for t1_iters iterations
  Step 4  composite reward + UCB1 → promote the top 2 to Tier 2
  Step 5  until the budget is used: all optimizers keep running; every k iterations
          rescore → maybe SWAP (with grace period and rollback) → inject on stagnation
          → pairwise elite sharing between the Tier 2 islands
  Step 6  return the best individual and every evaluated configuration
  ▼
confirm before select    re-score the 5 best distinct configurations with 5-fold CV
refit and score          train the winner on the train rows, score it once on the test rows,
                         measure prediction latency and model size → result.json, model.pkl
```

## Code layers

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Experiments  src/evosynth/experiments/                                   │
│  search · scaling · ablation · baselines · bench · nas · speedup         │
│  selection (confirm before select) · summary · stats · compare           │
│  run_context (one folder per run)                                        │
└─────────────────────────────────┬────────────────────────────────────────┘
┌─────────────────────────────────▼────────────────────────────────────────┐
│ Meta-control  src/evosynth/engine/                                       │
│  DynamicOptimizer (island mode) · SharedPopulationController (shared)    │
│  make_controller · UCB1Bandit · CompositeScoringEngine · TierManager     │
└─────────────────────────────────┬────────────────────────────────────────┘
                                  │ ask(n) / tell(individuals) / inject(…)
┌─────────────────────────────────▼────────────────────────────────────────┐
│ Optimizers  src/evosynth/optimizers/                                     │
│  GeneticAlgorithm · ParticleSwarm · DifferentialEvolution · CMAESOptimizer│
│  (external.py: Nevergrad baselines, not part of the portfolio)           │
└─────────────────────────────────┬────────────────────────────────────────┘
                                  │ vectors in [0,1]^d, evaluated in parallel
┌─────────────────────────────────▼────────────────────────────────────────┐
│ Evaluation  src/evosynth/{core,search_spaces,evaluators,benchmarks,…}/   │
│  decoding · TabularEvaluator · ImageCNNEvaluator · BenchmarkProblem      │
│  datasets (fixed splits) · features · models (factory, refit, inference) │
└──────────────────────────────────────────────────────────────────────────┘
          telemetry/: EventReporter → events.jsonl and the live dashboard
```

| Layer | Main classes | Page |
|---|---|---|
| Meta-control | `DynamicOptimizer`, `SharedPopulationController`, `make_controller`, `UCB1Bandit`, `CompositeScoringEngine`, `TierManager` | [Controllers](/reference/controller) |
| Optimizers | `GeneticAlgorithm`, `ParticleSwarm`, `DifferentialEvolution`, `CMAESOptimizer` | [Optimizers](/algorithms/) |
| Evaluation | `TabularEvaluator`, `ImageCNNEvaluator`, `BenchmarkProblem`, `decode_vector_to_dict` | [Evaluators](/reference/evaluator), [Benchmark Problems](/reference/benchmarks) |
| Experiments | one module per command, `RunContext` | [Commands](/guide/commands), [Run Folders and Files](/reference/run-files) |

## Design rules

* **Two small contracts.** An evaluator needs a `.space` (a ConfigSpace) and `evaluate(individual) → score`. An optimizer needs `ask(n)`, `tell(individuals)` and `inject(individuals)`. Anything that meets them plugs in.
* **One budget, counted in evaluations.** All optimizers draw from the same budget, so four optimizers do not cost four times as much. Batches are truncated to what remains, so the budget can never be exceeded.
* **Parallel evaluation.** Each batch is evaluated in a thread pool (`run.max_workers`; 0 means min(8, CPUs)). Tree libraries release Python's GIL while training, so threads give real parallelism. Each model uses one thread to avoid oversubscription.
* **Reproducible.** Every component draws from its own random generator derived from `run.seed`, so a run is reproduced exactly whatever the thread scheduling.
* **All settings in one place.** Every constant comes from `settings/*.toml` ([Configuration](/guide/configuration)).
* **Observable.** Every decision is written to `events.jsonl` and, when the relay is running, streamed to the [dashboard](/dashboard/overview). Telemetry can never slow down or crash a run.
* **Same treatment for every method.** Baselines use the same evaluator, the same confirm-before-select and the same refit, so only the search strategy differs.
