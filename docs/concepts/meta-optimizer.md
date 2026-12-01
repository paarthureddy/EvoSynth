# Meta-Optimizer (UCB1 Multi-Armed Bandit)

## The Meta-Optimization Concept

In standard optimization, an algorithm directly modifies candidate solutions:

$$\mathbf{x}_{t+1} = \text{Algorithm}(\mathbf{x}_t, \nabla f, \dots)$$

In **EvoSynth**, the system operates at a higher abstraction level as a **Meta-Optimizer**:

$$\text{Strategy}_{t+1} = \text{UCB1}(\text{Performance}(\mathcal{A}_1, \dots, \mathcal{A}_k))$$

The meta-optimizer treats each candidate search algorithm as an "arm" in a Multi-Armed Bandit framework. Instead of committing the entire evaluation budget (e.g., 2,500 model training runs) to one algorithm, EvoSynth adaptively routes budget chunks to whichever algorithm is demonstrating superior progress on the current landscape.

---

## UCB1 Formulation

The Upper Confidence Bound (UCB1) algorithm balances **Exploitation** (awarding trials to currently high-scoring algorithms) with **Exploration** (guaranteeing that stagnant or under-sampled algorithms are not permanently starved of budget):

$$\text{Score}_i = \bar{X}_i + c \cdot \sqrt{\frac{\ln N}{n_i}}$$

Where:
* $\bar{X}_i \in [0, 1]$ is the normalized **Composite Score** for algorithm $i$.
* $N$ is the total number of evaluations consumed across all algorithms.
* $n_i$ is the number of evaluations consumed specifically by algorithm $i$.
* $c$ is the exploration coefficient (default: $c = 0.1$, `[bandit]` in `settings/engine.toml`).

The bandit (`src/evosynth/engine/bandit.py`, class `UCB1Bandit`) is updated at every scoring call and makes every ranking decision: which two families are promoted to Tier 2 after the Tier 1 competition, and, at each checkpoint, whether the best Tier 1 family should SWAP with the weakest Tier 2 family (when its score is higher by more than 0.10). See [Cooperative Co-evolution](./cooperative-coevolution.md) for the safeguards around a SWAP.

### Why This Prevents Local Minima Trapping
If an aggressive optimizer like Particle Swarm Optimization (PSO) gets stuck in a local minimum, its composite improvement rate drops ($\bar{X}_{PSO} \to 0$). Simultaneously, the exploration bonus for Genetic Algorithm (GA) or Differential Evolution (DE) grows as $N$ increases. The UCB1 score forces the controller to divert resources to GA/DE, which break out of the local basin via stochastic crossover and differential mutations.

## The cost-aware reward

With `[bandit] reward = "composite_per_cost"`, the reward is the composite score divided by the optimizer's **relative cost per evaluation** since its last scoring call: its mean cost per evaluation over the mean of all the optimizers scored together, clipped to the range 0.25–4. An optimizer whose evaluations cost twice the average then needs twice the composite to rank the same.

The cost is the evaluator's reported cost when it has one (on the surrogate benchmark: the predicted training seconds), and otherwise the measured evaluation seconds.

**Example.** Composites 0.50 / 0.60 / 0.70 / 0.40 (GA / PSO / DE / CMA-ES) and costs per evaluation 2 / 1 / 4 / 1 seconds give relative costs 1 / 0.5 / 2 / 0.5 and rewards 0.50 / 1.20 / 0.35 / 0.80: DE drops from first to last.

**What it did.** This is the configuration reported in the paper: against DE alone it used about a quarter less training compute at the same accuracy, on two seed sets. Its own saving against the default reward was inconsistent (0.99× and 0.84× on the two seed sets), so most of the saving comes from the portfolio itself. On real data it uses measured time, which makes the search path depend on the machine; the code default therefore stays `composite`.
