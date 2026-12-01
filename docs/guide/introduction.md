# Introduction

**EvoSynth** tunes the hyperparameters of a machine-learning model with a portfolio of four evolutionary optimizers, and decides *while it runs* which of them gets the evaluation budget.

## The problem

Tuning a model means searching a space of configurations: which model family, which feature engineering, which learning rate, depth, number of trees and so on. Every candidate costs a training run, so the number of evaluations is the budget.

Many optimizers can drive that search, and they behave differently:

| Optimizer | How it searches | Typical strength | Typical weakness |
|---|---|---|---|
| Genetic Algorithm (GA) | Recombines and mutates good configurations | Broad exploration | Slow to converge |
| Particle Swarm (PSO) | Moves particles toward their own and the swarm's best | Fast progress | Collapses early on noisy landscapes |
| Differential Evolution (DE) | Builds candidates from scaled differences between members | Robust steps that shrink as the population converges | Needs diversity |
| CMA-ES | Samples from a distribution whose covariance adapts | Fine-tuning correlated parameters | Heavier, prefers smooth landscapes |

By the No Free Lunch theorem, no optimizer is best on every problem. Which one suits a given dataset is known only after running them all, so committing the whole budget to one is a gamble, and running all of them multiplies the cost.

## The idea

EvoSynth runs all four on the same search space and lets them share one budget:

1. **One encoding.** Every configuration is a vector in [0,1]<sup>d</sup>, so all four optimizers can work on the same candidates, including categorical choices such as the model family ([Search Space and Encoding](/concepts/search-space)).
2. **A bandit decides the allocation.** A UCB1 multi-armed bandit treats each optimizer as an arm. Its reward is a composite of five measured signals (fitness, speed, efficiency, diversity and trend), optionally divided by each optimizer's cost per evaluation ([UCB1 Bandit](/concepts/bandit), [Composite Reward](/concepts/composite-reward)).
3. **Two ways to combine them.** In **island mode** the optimizers compete in two tiers with promotion, swaps, rollback and elite exchange ([Island Mode](/concepts/island-mode)). In **shared-population mode** they create offspring from one population and are credited by how many of their offspring survive ([Shared-Population Mode](/concepts/shared-population)).
4. **Careful selection.** Before the final pick, the five best configurations are re-scored with 5-fold cross-validation; the winner is refitted once and scored once on rows no search has seen ([Selection and Final Model](/concepts/selection)).

![EvoSynth architecture](/arch_v3.png)

## What is new, and what is not

Combining optimizers is not new. Population-based algorithm portfolios and AMALGAM share a budget among evolutionary algorithms, and Nevergrad's NGOpt chooses an optimizer from the problem's properties. EvoSynth's contribution is a careful measurement of whether an online portfolio pays off for hyperparameter optimization, and in what: accuracy, compute or time. That is why the project reports what did not work as clearly as what did, and keeps a record of every claim it had to correct ([Corrections and History](/results/history)).

## What the measurements show

On 12 YAHPO Gym surrogate benchmark tasks, 5 seeds and 18 methods ([Results at a Glance](/results/)):

* **Accuracy.** Statistically level with the best single optimizers (DE and PSO); significantly better than Optuna TPE, random search, GA alone and Nevergrad's NGOpt.
* **Compute.** With the cost-aware reward, about a quarter less training compute than DE at the same accuracy, compared task by task, and confirmed on fresh seeds under a decision rule written down before the runs.
* **Not shown.** No wall-clock win at equal parallelism, no advantage over PSO alone, and no per-task choice that beats always running DE.

On four real datasets (Covertype, Adult, Poker Hand, HIGGS), EvoSynth is within 0.12 points of the best other tuner on each ([Real-Data Study](/results/real-data)).

## Capabilities

| Area | What EvoSynth provides |
|---|---|
| Controllers | Island mode (two tiers) and shared-population mode, behind one factory, `make_controller` |
| Rewards | Composite of five signals, min-max or rank normalised, optionally per unit of cost |
| Selection | Raw best, confirm the top 5 with 5-fold CV, or confirmation paid from the search budget |
| Search spaces | An 8-dimensional tabular space (four model families, three feature-engineering strategies, six hyperparameters), the YAHPO `rbv2` spaces (up to 39 dimensions, conditional), and a CNN space for architecture search |
| Data | Seven tabular datasets and Fashion-MNIST, with fixed held-out test rows; 12 surrogate benchmark tasks with noise calibrated on real data |
| Baselines | Each optimizer alone, Optuna TPE, random search, Nevergrad (NGOpt, DE, PSO, CMA), FLAML and untuned models, all with the same selection and refit |
| Reproducibility | One seed reproduces a run; every setting lives in `settings/*.toml`; every run folder records its full settings |
| Observability | Every decision in `events.jsonl` and live in a React dashboard |

## Next steps

* Try it: [Quick Start](/guide/quick-start).
* Understand the engine: [Architecture](/concepts/architecture).
* Check the evidence: [Results at a Glance](/results/).
