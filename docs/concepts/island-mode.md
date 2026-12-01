# Island Mode

The island mode (`[engine] population_mode = "islands"`, the default) runs each optimizer on its own island. The four compete in Tier 1; the two most promising are promoted to Tier 2 and get most of the budget; the others keep running in Tier 1 and can swap back in.

```text
              Initial population (N vectors, evaluated)
                              │
                 stratified split by fitness rank
               ┌──────────────┴──────────────┐
               ▼                             ▼
     Tier 1: 40% of N               Tier 2 reserve: 60% of N
     4 islands of N/10                2 groups of 30% of N
     ┌─────┬─────┬─────┬─────┐
     │ GA  │ PSO │ DE  │CMAES│
     └─────┴─────┴─────┴─────┘
               │  composite reward + UCB1
               ▼
   Top 2 families promoted to Tier 2 (each: its Tier 1 island + one reserve group)
      ┌────────┴────────┐
      ▼                 ▼
   Island A          Island B          the other two keep running in Tier 1
      ▲                 ▲              and may SWAP in at a checkpoint
      └── pairwise elite sharing ──┘
```

## The steps

### 1. Initial population

N random vectors are evaluated in parallel. With the presets N = 40; the engine default is 100.

### 2. Stratified tier split

The population is sorted by score and cut into rank strata. Each Tier 1 island and each reserve group gets one member drawn from each stratum, so every island starts with a similar mix of good and weak configurations and no optimizer gets a head start.

| N | Tier 1 total | Per island | Reserve | Each reserve group | Each Tier 2 island |
|---|---|---|---|---|---|
| 40 (presets) | 16 | 4 | 24 | 12 | 4 + 12 = 16 |
| 100 (default) | 40 | 10 | 60 | 30 | 10 + 30 = 40 |

Islands need at least 4 members, so N must be at least 40. Two other splits exist for the ablation: `random` (a shuffle) and `elite` (the best 40% in rank order, the v1 behaviour that gave GA the best members).

### 3. Tier 1 competition

Each optimizer runs `t1_iters` iterations on its island, asking for one island's worth of candidates per iteration. At every k-th iteration an island whose best did not improve has half of its members replaced by fresh random vectors.

### 4. Promotion

The four islands are scored with the [composite reward](/concepts/composite-reward), and the [UCB1 bandit](/concepts/bandit) ranks them. The top two families are **promoted**: each gets a Tier 2 island made of its Tier 1 island plus one reserve group. The other two keep their Tier 1 islands.

### 5. Tier 2, with checkpoints

All six islands keep running until the budget is used. Every k iterations the controller holds a **checkpoint**: it rescores every island and applies the safeguards below. With `engine.auto_k` (on by default), k is lowered automatically so that Tier 2 reaches at least two checkpoints. For example, `evosynth run --full` (budget 500, N 40, 5 Tier 1 iterations) leaves about 9 Tier 2 iterations, so k = 3.

### 6. Result

The controller returns the best individual and every evaluated configuration; [confirm before select](/concepts/selection) then picks the final configuration.

## Safeguards at each checkpoint

### SWAP

If the best Tier 1 family's UCB score beats the weakest Tier 2 family's by more than the margin (0.10, an absolute difference), the two exchange tiers. The challenger takes over the Tier 2 island; the demoted family returns to Tier 1 with the top members of its old island and enters a cooldown of 2k iterations.

### Grace period and rollback

A swapped-in family has 5 iterations to improve the global best. If it does not, the swap is **rolled back**: the demoted family's Tier 2 island is restored from a snapshot, and the challenger returns to Tier 1 with fresh random members and a cooldown.

### Injection on stagnation

A Tier 2 island without improvement for 3 consecutive checkpoints has its worst 20% replaced by fresh random vectors. The optimizer is told through `inject`, so its internal state stays consistent: PSO resets the replaced particles, CMA-ES restarts its distribution around the new population.

### Pairwise elite sharing

The two Tier 2 islands exchange elites: island A's worst 20% are replaced by island B's best 20%, and vice versa. Tier 1 islands do not take part.

All percentages, limits and margins are in `settings/engine.toml` (`[engine]`, `[safeguards]`); see the [Settings Reference](/reference/settings#engine).

## A real run

Step 4 of the v2 Covertype run (500 evaluations; after 5 Tier 1 iterations, 120 evaluations used):

| Family | Best CV | Diversity | Composite | Bonus | UCB | Decision |
|---|---|---|---|---|---|---|
| DE | 81.82% | 0.284 | 0.961 | 0.049 | **1.010** | promoted |
| CMA-ES | 82.08% | 0.224 | 0.417 | 0.049 | **0.466** | promoted |
| PSO | 81.90% | 0.050 | 0.295 | 0.049 | 0.344 | stays in Tier 1 |
| GA | 80.09% | 0.009 | 0.000 | 0.049 | 0.049 | stays in Tier 1 |

DE ranked first although CMA-ES had the better score, because DE was still improving and had the most diverse island; PSO's island had collapsed (diversity 0.05). At the first checkpoint GA displaced DE by a SWAP (UCB 0.592 against 0.369), failed to improve the global best within its grace period and was rolled back. CMA-ES then found the winning configuration: 82.35% search CV, 84.84% after confirmation, **93.89%** on the held-out test rows.

Every scoring table is printed in the run's `run.log`, every decision is in `events.jsonl`, and the controller keeps both in `scoring_history` and `decisions`.

## Budget

The budget is counted in evaluations and shared, not multiplied. Injections and the re-seeding after a rollback cost evaluations; the scoring itself costs nothing measurable. Confirmation happens after the search and is reported separately.

## How it did

On the benchmark the island mode with default settings ranks with the best single optimizers but is not significantly different from them; with the cost-aware reward it uses about a quarter less compute than DE at the same accuracy ([Results](/results/)). None of the 20 one-factor changes to its constants made a significant difference ([Ablations and Replication](/results/ablations)).
