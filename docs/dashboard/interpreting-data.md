# Reading the Metrics

What the numbers in the scoring tables and on the dashboard mean, and what normal values look like. The definitions are on [Composite Reward](/concepts/composite-reward).

## Diversity (D)

How spread out an island's configurations are in the latent space, from 0 to 1.

| Value | Meaning |
|---|---|
| about 0.2–0.7 | Normal |
| below 0.1 | The island has collapsed onto one region. If it also stops improving, it gets random injection |
| high in Tier 1 | Welcome: broad exploration |
| falling in Tier 2 | Expected: the island is converging |

In the v2 Covertype run, PSO's Tier 1 island had collapsed to 0.05 before promotion, and it was not promoted.

## Speed (S) and trend (T)

Speed is the improvement of an optimizer's best since its last scoring call; trend is the slope of its best over the last three calls. A positive value means the optimizer is still improving; 0 means a plateau. One lucky jump moves speed fully but trend only partly.

## Efficiency (E)

Speed per unit of cost spent since the last call. Two optimizers with the same improvement differ in efficiency if one used more expensive configurations, for example larger forests.

## Composite, bonus and UCB score

> UCB score = composite (or cost-aware reward) + bonus

* **Composite:** the weighted sum of the five normalised signals, relative to the islands scored at the same moment. The best island on a signal gets 1, the worst 0.
* **Bonus:** c · √(ln N / n<sub>i</sub>), the exploration premium for optimizers that have used less of the budget. With c = 0.1 it is typically 0.04–0.08 and mainly breaks near-ties.
* **UCB score:** what the bandit ranks. Promotion takes the top two; a Tier 1 optimizer swaps into Tier 2 when its UCB score exceeds the weaker Tier 2 optimizer's by more than 0.10.

## Decisions in the switch feed

| Action | Meaning |
|---|---|
| `Promotion` | After Tier 1, the top two optimizers move to Tier 2 |
| `Swap` | A Tier 1 optimizer replaces the weaker Tier 2 one |
| `Rollback` | The swapped-in optimizer did not improve the global best within 5 iterations; the swap is undone |
| `Injection` | A stagnant island had its worst members replaced by fresh random configurations |
| `Elite Sharing` | The two Tier 2 islands exchanged their best 20% |
| `Shares` | Shared mode: how this generation's offspring are split among the optimizers |
