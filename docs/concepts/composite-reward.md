# Composite Reward

## Why not just the best score?

Judging an optimizer only by its best score so far fails in two ways:

* an optimizer can hold one lucky high score while its population has collapsed and stopped improving;
* an optimizer can be improving quickly from a lower start and be discarded before it catches up.

EvoSynth therefore scores each optimizer (each island, in island mode) on five measured signals and combines them into one **composite reward**, which the [UCB1 bandit](/concepts/bandit) uses for every decision.

## The five signals

Measured at every scoring call (after Tier 1 and at every checkpoint), per island:

| Signal | Definition | Rewards |
|---|---|---|
| **Fitness** F | Best score in the island | Being good now |
| **Speed** S | max(best<sub>t</sub> − best<sub>t−1</sub>, 0): improvement of the family's best since its last scoring call | Making progress |
| **Efficiency** E | S divided by the cost spent on that family since its last scoring call (the evaluator's reported cost, otherwise seconds) | Progress per unit of compute |
| **Diversity** D | Mean pairwise Euclidean distance between the island's latent vectors, divided by √d, so D ∈ [0, 1] | Still exploring, not collapsed |
| **Trend** T | Least-squares slope of the family's best over its last 3 scoring calls | Sustained momentum |

Diversity is measured on the configurations, not on their scores: two configurations with the same accuracy but very different hyperparameters count as diverse. Speed and trend differ on purpose: one lucky jump moves speed fully but trend only partly.

## Normalisation and weights

Each signal is normalised across the islands scored together, so the best island on a signal gets 1 and the worst 0; when all tie, each gets 0.5. The composite is a weighted sum:

> composite = 0.30 F + 0.25 S + 0.15 E + 0.15 D + 0.15 T

The weights are in `settings/engine.toml` (`[composite]`) and must sum to 1. Because the score is relative to the islands scored at the same moment, it compares optimizers with each other; it is not an absolute quality measure.

## Worked example

Four Tier 1 islands after 3 iterations:

| Family | Fitness (%) | Speed | Efficiency | Diversity | Trend |
|---|---|---|---|---|---|
| GA | 86.2 | 0.4 | 0.04 | 0.31 | 0.20 |
| PSO | 85.1 | 1.1 | 0.12 | 0.42 | 0.55 |
| DE | 84.6 | 0.0 | 0.00 | 0.47 | 0.00 |
| CMA-ES | 85.6 | 0.6 | 0.05 | 0.22 | 0.30 |

For GA: fitness (86.2 − 84.6) / 1.6 = 1 → 0.30 × 1 = 0.300; speed 0.4 / 1.1 = 0.364 → 0.091; efficiency 0.04 / 0.12 = 0.333 → 0.050; diversity (0.31 − 0.22) / 0.25 = 0.36 → 0.054; trend 0.20 / 0.55 = 0.364 → 0.055. Composite: **0.549**.

| Family | Composite |
|---|---|
| PSO | 0.764 |
| GA | 0.549 |
| CMA-ES | 0.468 |
| DE | 0.150 |

PSO ranks first despite a lower best score than GA, because it is improving fastest and most cheaply. The [bandit](/concepts/bandit) then adds the exploration bonus.

## Rank normalisation

With `[composite] normalisation = "rank"`, each signal is replaced by its rank among the islands, scaled to [0, 1] (ties share their average rank). Min-max normalisation lets one extreme value squeeze the others together: if one island improved by 5 points and the others by 0.1–0.3, the others all land near 0. Ranks are robust to that. On the benchmark, rank normalisation made no significant difference.

## Cost-aware reward

The composite can be divided by each optimizer's relative cost per evaluation before the bandit uses it. See [UCB1 Bandit](/concepts/bandit#the-cost-aware-reward).

## Does each signal earn its place?

The ablation raised each of the five weights by half and halved it, one at a time (the other four rescaled so the weights still sum to 1). None of these 10 changes, nor any of the other 10 one-factor changes, made a significant difference after Holm correction; all lay within ±0.43 points ([Ablations and Replication](/results/ablations)). The composite is therefore a reasonable default, but the data do not single out any signal as essential.
