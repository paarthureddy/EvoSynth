# Shared-Population Mode

The shared-population mode (`[engine] population_mode = "shared"`) makes all four optimizers work on the **same** individuals, in the style of AMALGAM (Vrugt & Robinson, 2007). There are no islands and no tiers.

```bash
evosynth run --set engine.population_mode=shared --variant shared
```

## Why it exists

The island mode keeps the optimizers apart and connects them only through promotion, swaps and elite exchange. A review objection was that the optimizers then never cooperate on one population. In this mode they do: every generation, each one creates offspring from the same population, and they are credited by how many of their offspring survive.

## The loop

1. **Initial population.** N random vectors are evaluated: the shared population P.
2. **Shares.** Each generation creates N offspring. Every optimizer gets at least 10% of them (`[shared] min_share`); the rest is split in proportion to its bandit score (reward plus the UCB1 bonus), with largest-remainder rounding.
3. **Offspring from the same P.**
   * **GA:** tournament selection, arithmetic crossover, Gaussian mutation.
   * **DE:** rand/1/bin, with base, difference and target vectors drawn from P.
   * **PSO:** each individual carries a velocity and a personal best; P's best is the global best; a child inherits its parent's updated velocity and personal best.
   * **CMA-ES:** mean and covariance re-estimated from the best half of P every generation (blended with the previous covariance), then sampled.
4. **Survival.** Parents and offspring are merged and the best N survive.
5. **Credit.** An optimizer's survival rate is the share of its offspring that entered the new P. Its reward is an exponentially weighted mean: reward ← 0.5 · reward + 0.5 · rate (`[shared] reward_memory`). With the [cost-aware reward](/concepts/bandit#the-cost-aware-reward), the rate is first divided by the optimizer's relative cost per evaluation.

## Example of the shares

N = 40, so each optimizer gets at least 4 offspring and 24 are free. Bandit scores of 0.25 / 0.50 / 0.35 / 0.10 (GA / PSO / DE / CMA-ES, sum 1.20) split the free 24 as 5 / 10 / 7 / 2, so the shares are **9 / 14 / 11 / 6**.

## Same interface as the island mode

Every command builds its controller with `make_controller`, which returns `SharedPopulationController` in this mode and `DynamicOptimizer` otherwise. Both use the same budget, evaluator, confirm-before-select and result fields. The shared controller also records `shares_history`: every generation's shares, survival rates and scores.

On the dashboard, this mode shows the budget, the best scores and one `Shares` decision per generation (for example `GA:9 PSO:14 DE:11 CMAES:6`); the tier chips stay empty because there are no tiers.

## How it did

On the 12-task benchmark the shared mode had the best mean rank of the EvoSynth variants (4.83, second of all 18 methods after DE alone) and was statistically level with the island mode and with DE alone. It had the lowest mean overtuning (0.051 points, against 0.087 for DE) and the best anytime curve from about 150 to 450 evaluations, but neither difference is significant. On Covertype it gave the smallest and fastest of the tuned models (9.6 ms per row, 361 MB).
