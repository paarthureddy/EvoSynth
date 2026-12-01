# System Architecture

EvoSynth is structured into three clean, decoupled architectural layers.

![EvoSynth system architecture: search space and evaluation, the portfolio controller in island or shared-population mode, credit assignment with the UCB1 bandit, and selection and output](/arch_v3.png)

*The system end to end. (1) Configurations are vectors in [0,1]<sup>d</sup>; the evaluator returns a score and a cost, and N random vectors form the initial population. (2) The portfolio controller runs GA, PSO, DE and CMA-ES either as islands in two tiers, with promotion, swaps, rollback and elite exchange, or on one shared population (AMALGAM-style). (3) Per-optimizer statistics give a composite or cost-aware reward and a UCB1 score that decides the allocation. (4) The best candidates are confirmed before the final pick, which is refitted once and scored once on held-out rows.*

In code, the layers are:

```text
EvoSynth System Architecture
┌────────────────────────────────────────────────────────────────────────┐
│                        Meta-Control Layer                              │
│  • DynamicOptimizer (Controller)                                       │
│  • UCB1 Multi-Armed Bandit Controller                                  │
│  • Composite Scoring Engine (Fitness, Speed, Efficiency, Diversity,    │
│    Trend)                                                              │
│  • Tier Manager (stratified split, pairwise elite sharing)             │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Ask / Tell Iteration Loops
┌──────────────────────────────────▼─────────────────────────────────────┐
│                      Worker Optimizer Layer                            │
│  • GeneticAlgorithm (GA)            • DifferentialEvolution (DE)       │
│  • ParticleSwarm (PSO)              • CMAESOptimizer (CMA-ES)          │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Parallel Vector Evaluation
┌──────────────────────────────────▼─────────────────────────────────────┐
│                     Evaluation & Search Space Layer                    │
│  • Universal Latent Space Continuous Mapper ([0, 1]^n)                 │
│  • TabularEvaluator (XGBoost, LightGBM, RandomForest, ExtraTrees)      │
│  • ImageCNNEvaluator (PyTorch CNN Neural Architecture Search)          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Meta-Control Layer (`src/evosynth/engine`)

* **`DynamicOptimizer`:** Coordinates the run: initial population, stratified tier split, Tier 1 competition, promotion, Tier 2 checkpoints (SWAP, rollback, injection, elite sharing). It records every scoring call (`scoring_history`) and every decision (`decisions`).
* **`UCB1Bandit`:** Implements the Upper Confidence Bound algorithm:
  $$UCB1_i = \bar{X}_i + c \cdot \sqrt{\frac{\ln N}{n_i}}$$
  Where $\bar{X}_i$ is the composite score, $N$ is total evaluations used, $n_i$ is evaluations granted to arm $i$, and $c = 0.1$. Its ranking decides promotion and SWAP.
* **`CompositeScoringEngine`:** Scores every island on 5 min-max normalised metrics (see [Composite Scoring](../concepts/composite-scoring.md)):
  $$\text{Composite} = 0.30\,\text{Fitness} + 0.25\,\text{Speed} + 0.15\,\text{Efficiency} + 0.15\,\text{Diversity} + 0.15\,\text{Trend}$$
* **`TierManager`:** Splits the initial population (40% to four Tier 1 islands, 60% to two reserve groups, stratified by fitness rank) and performs pairwise elite sharing between the two Tier 2 islands.
* **`SharedPopulationController`** (`engine/shared.py`): the shared-population mode. One population is shared by all four optimizers; each generation they create offspring in shares set by the bandit, the best survive, and each optimizer's credit is the share of its offspring that survived ([Cooperative Co-evolution](../concepts/cooperative-coevolution.md)). `make_controller` returns it when `[engine] population_mode = "shared"`, and `DynamicOptimizer` otherwise.
* **Reward options:** the bandit's reward is the composite, or with `[bandit] reward = "composite_per_cost"` the composite divided by the optimizer's relative cost per evaluation ([Meta-Optimizer](../concepts/meta-optimizer.md)); the composite's metrics are min-max or rank normalised.

---

## 2. Worker Optimizer Layer (`src/evosynth/optimizers`)

All optimizers conform to a decoupled **Ask / Tell** interface:
* `ask(n)`: Generates $n$ candidate latent vectors $\mathbf{z} \in [0, 1]^d$.
* `tell(individuals)`: Ingests evaluated candidate solutions with their fitness scores to update internal populations, velocity vectors, or covariance matrices.
* `inject(individuals)`: Replaces the worst members with already-evaluated individuals (random injection, elite sharing) and keeps the optimizer's internal state consistent.

Nevergrad's NGOpt, DE, PSO and CMA (`optimizers/external.py`) follow the same shape, but they are **baselines** for comparison, not members of the portfolio.

Each optimizer draws all randomness from its own seeded generator, so a run is reproducible from `run.seed`.

---

## 3. Evaluator & Search Space Layer (`src/evosynth/core`, `evaluators`, `search_spaces`)

* **Universal Latent Space:** Maps mixed categorical, integer, and log-scale continuous parameters into a unified $[0, 1]^d$ hypercube.
* **Asynchronous Parallelism:** Evaluates candidate configurations across multi-core workers via `concurrent.futures.ThreadPoolExecutor`.
* **Early Stopping:** XGBoost and LightGBM stop after 10 rounds without improvement on a slice of the *training* fold; the scored fold is never used for early stopping.
* **Fixed splits:** Every dataset's held-out test rows are split off first; the search cross-validates on search rows, and the selected configuration is refitted on train rows and scored once on the test rows.
* **Surrogate benchmark** (`src/evosynth/benchmarks`): `BenchmarkProblem` stands in for the tabular evaluator with the same interface. It wraps a YAHPO Gym surrogate, adds noise calibrated on real data to give the search score, keeps the noise-free prediction as the test score, and reports the predicted training time as the cost of each evaluation.
