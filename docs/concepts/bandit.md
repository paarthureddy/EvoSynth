# UCB1 Bandit

## Optimizers as arms

EvoSynth treats each optimizer as an arm of a multi-armed bandit. Instead of committing the whole budget to one optimizer, it keeps measuring how each is doing and moves the budget toward the ones making progress, while never starving the others completely.

The bandit (`src/evosynth/engine/bandit.py`, class `UCB1Bandit`) is updated at every scoring call and makes every ranking decision:

* in island mode, which two families are promoted after Tier 1, and whether the best Tier 1 family should SWAP with the weakest Tier 2 family at a checkpoint ([Island Mode](/concepts/island-mode));
* in shared mode, how each generation's offspring are split among the optimizers ([Shared-Population Mode](/concepts/shared-population)).

## The UCB1 score

For optimizer *i*:

> UCB<sub>i</sub> = R<sub>i</sub> + c · √( ln N / n<sub>i</sub> )

| Symbol | Meaning |
|---|---|
| R<sub>i</sub> | The reward: the [composite reward](/concepts/composite-reward) in [0, 1], or the cost-aware reward below |
| N | Evaluations used by the whole run so far |
| n<sub>i</sub> | Evaluations used by optimizer *i* |
| c | Exploration constant, 0.1 (`[bandit] c`) |

The first term favours what works now (exploitation). The second, the **bonus**, grows for optimizers that have used little of the budget (exploration), so an optimizer that was unlucky early can still win budget back. With c = 0.1 the bonus is typically 0.04–0.08: it mainly breaks near-ties in favour of the less-used optimizer.

**Example.** After Tier 1 with N = 40 and 3 iterations, each optimizer has used 12 evaluations and the run 88. Every bonus is 0.1 · √(ln 88 / 12) = 0.061. With composites 0.764 (PSO), 0.549 (GA), 0.468 (CMA-ES) and 0.150 (DE), the UCB scores are 0.825, 0.611, 0.529 and 0.211, so PSO and GA are promoted.

## The cost-aware reward {#the-cost-aware-reward}

With `[bandit] reward = "composite_per_cost"`, the reward is divided by the optimizer's **relative cost per evaluation** since its last scoring call:

> R<sub>i</sub> = composite<sub>i</sub> / clip( c̄<sub>i</sub> / c̄ , 0.25 , 4 )

where c̄<sub>i</sub> is optimizer *i*'s mean cost per evaluation and c̄ the mean over the optimizers scored together. An optimizer whose evaluations cost twice the average needs twice the composite to rank the same. The clip keeps one extreme cost from dominating.

**What counts as cost.** The evaluator's reported cost when it has one: on the surrogate benchmark, the predicted training time. Otherwise the measured evaluation time.

**Example.** Composites 0.50 / 0.60 / 0.70 / 0.40 (GA / PSO / DE / CMA-ES) and costs per evaluation of 2 / 1 / 4 / 1 seconds give a mean cost of 2, relative costs of 1 / 0.5 / 2 / 0.5, and rewards of 0.50 / 1.20 / 0.35 / 0.80. DE drops from first to last because its evaluations cost twice the average.

```bash
evosynth run --set bandit.reward=composite_per_cost --variant cost
```

### What it did

This is the configuration the paper reports. Against DE alone it used 0.77× DE's total compute at the same accuracy on seeds 0–4, and 0.73× on fresh seeds 5–9 ([Surrogate Benchmark](/results/benchmark#compute)).

Two caveats:

* **Most of the saving comes from the portfolio itself.** The default reward also used 0.78× DE's compute on seeds 0–4. Against the default reward, the cost-aware reward saved 0.99× on seeds 0–4 and 0.84× on seeds 5–9: inconsistent.
* **Measured time makes runs machine-dependent.** On real data the cost is measured seconds, which depend on the machine and on how many threads run in parallel. The same seed chose a different model with one and with eight threads on three of four datasets. A predicted cost would fix this, which is why the code default stays `composite`.

## Why this helps escape local optima

If an exploitative optimizer such as PSO gets stuck, its speed and trend drop to zero and its composite falls, while the bonus of the optimizers it starved keeps growing. Their UCB scores overtake it, and the budget moves to them. In island mode this is exactly what a SWAP does.
