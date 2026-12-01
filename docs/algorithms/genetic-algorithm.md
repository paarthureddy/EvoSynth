# Genetic Algorithm (GA)

**Role:** broad exploration by recombining good configurations, with light mutation.
**Code:** [`src/evosynth/optimizers/ga.py`](https://github.com/paarthureddy/EvoSynth/blob/main/src/evosynth/optimizers/ga.py) · constants in `[optimizers.ga]`.

## How it works

Each iteration, for every child requested:

1. **Parent selection.** Binary tournament, twice: draw 2 members at random and keep the fitter one as parent 1; repeat for parent 2.
2. **Arithmetic crossover.** Each gene of the child is a random blend of the parents: z<sub>j</sub> = α<sub>j</sub> p<sub>1,j</sub> + (1 − α<sub>j</sub>) p<sub>2,j</sub>, with α<sub>j</sub> drawn uniformly from [0, 1].
3. **Gaussian mutation.** Each gene, with probability 0.1, gets noise from N(0, 0.1²) added.
4. **Bounds.** The child is clipped to [0, 1].

After evaluation, `tell` applies **(μ+λ) elitism**: parents and children are pooled, sorted by score, and the best `pop_size` survive. The best individual is therefore never lost.

| Setting | Default | Meaning |
|---|---|---|
| `mutation_rate` | 0.1 | Probability that a gene is mutated |
| `mutation_sigma` | 0.1 | Standard deviation of the mutation noise |
| `tournament_size` | 2 | Candidates per parent tournament |

**Cold start.** With fewer than 2 members, `ask` returns uniform random vectors.

## Character

Blending parents explores the space between good configurations, and per-gene weights let a child take some genes mostly from one parent and others from the other. Strong elitism keeps progress, but with only light mutation the population can lose diversity: in the v2 Covertype ablation GA alone ended with the lowest diversity (0.085).

## How it did

GA alone was the weakest of the four on the benchmark: mean rank 11.5 of 18, significantly below EvoSynth (Holm p = 0.038). It was the best single optimizer on only 1 of 12 tasks. Inside the portfolio, the bandit gives it little budget when it stalls; on Covertype it won a SWAP into Tier 2 and was rolled back when it failed to improve.
