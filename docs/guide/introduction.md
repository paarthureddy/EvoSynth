# Introduction to EvoSynth

## What is EvoSynth?

**EvoSynth** selects among evolutionary optimizers online while it tunes hyperparameters.

Hyperparameter optimizers differ in how they search, and by the No Free Lunch theorem none is best on every problem. Which one suits a given task is known only after running them all, so committing the whole budget to one is a gamble, and running all of them multiplies the cost.

EvoSynth runs a portfolio of four evolutionary optimizers on the same search space:
* **Genetic Algorithm (GA)**: selection, crossover and mutation.
* **Particle Swarm Optimization (PSO)**: particles move with momentum toward their own and the swarm's best positions.
* **Differential Evolution (DE)**: new candidates from scaled differences between population members.
* **CMA-ES**: samples from a multivariate normal distribution whose covariance adapts to the landscape.

A **UCB1 multi-armed bandit** moves the evaluation budget, during the run, to whichever optimizer is making progress. The optimizers either compete on **islands in two tiers** (promotion, swaps with rollback, elite exchange) or work on **one shared population** (AMALGAM-style). An optional **cost-aware reward** favours optimizers whose evaluations are cheap. Before the final pick, the best candidates are **re-scored with 5-fold cross-validation**.

Combining optimizers is not new: population-based algorithm portfolios and AMALGAM share a budget among evolutionary algorithms. What EvoSynth contributes is a measurement of whether it pays off for hyperparameter optimization, and in what: accuracy, compute or time.

## What the measurements show

On 12 surrogate benchmark tasks with 5 seeds and 18 methods ([Results](./results.md)):
* **Accuracy:** statistically level with the best single optimizer (DE) and with PSO; significantly better than Optuna TPE, random search, GA alone and Nevergrad's NGOpt.
* **Compute:** about a quarter less training compute than DE at the same accuracy, confirmed on fresh seeds under a rule fixed before running.
* **Not shown:** no time win at equal parallelism, no advantage over PSO alone, and no per-task selection better than always using DE.

## Core Capabilities at a Glance

* **Two controller modes:** islands in two tiers, or a shared population.
* **Rewards:** a composite of fitness, speed, efficiency, diversity and trend, optionally per unit of cost, with min-max or rank normalisation.
* **Robust selection:** raw, confirm-top-5, or confirmation taken from the search budget.
* **Search spaces:** EvoSynth's 8-dimensional tabular space (XGBoost, LightGBM, Random Forest, ExtraTrees, a feature-engineering choice and six hyperparameters), the YAHPO Gym benchmark spaces (up to 39 dimensions, with conditional hyperparameters), and a CNN space for neural architecture search.
* **Benchmarks:** 12 YAHPO Gym surrogate tasks with noise calibrated on real data, and real datasets (Covertype, HIGGS, Adult, Airlines, Poker Hand, MiniBooNE, Jannis) with fixed held-out test rows.
* **Baselines:** each optimizer alone, Optuna TPE, random search, Nevergrad (NGOpt, DE, PSO, CMA), FLAML and untuned models, all with the same selection and refit.
* **Reproducible:** one seed reproduces a run exactly; every setting lives in `settings/*.toml`.
* **Glass-box telemetry:** live streaming via Server-Sent Events into a React dashboard.
