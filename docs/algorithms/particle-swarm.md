# Particle Swarm Optimization (PSO)

**Role:** fast exploitation; particles accelerate toward the best regions found.
**Code:** [`src/evosynth/optimizers/pso.py`](https://github.com/paarthureddy/EvoSynth/blob/main/src/evosynth/optimizers/pso.py) · constants in `[optimizers.pso]`.

## How it works

Each particle has a position **x**, a velocity **v** and the best position it has seen (personal best **p**); the swarm keeps its global best **g**. Every proposal moves one particle:

> **v** ← w **v** + c<sub>1</sub> r<sub>1</sub> (**p** − **x**) + c<sub>2</sub> r<sub>2</sub> (**g** − **x**)
> **x** ← clip(**x** + **v**, 0, 1)

with r<sub>1</sub>, r<sub>2</sub> drawn uniformly from [0, 1] per dimension. The first term keeps momentum, the second pulls toward the particle's own best, the third toward the swarm's best.

| Setting | Default | Meaning |
|---|---|---|
| `w` | 0.5 | Inertia |
| `c1` | 1.5 | Pull toward the personal best |
| `c2` | 1.5 | Pull toward the global best |
| `init_velocity` | 0.1 | Initial velocities drawn from U(−0.1, 0.1) |

**Seeding.** The first `tell` stores the seed individuals. On the first `ask`, each becomes a particle (position = its vector, personal best = its score, a small random velocity), padded with random particles up to `pop_size`, and the swarm is **moved immediately**, so no evaluation is spent re-scoring the seeds.

**Round robin.** A cursor moves to the next particle on every proposal, so every particle moves even when fewer candidates than the swarm size are asked for. `tell` maps each result back to the particle that proposed it and updates its personal best and the global best.

**Injection.** `inject` resets the worst particles to the injected positions with new velocities, and updates the global best if a newcomer beats it.

## Character

PSO converges quickly toward the personal and global bests. It is the most exploitative of the four and the most prone to collapse on noisy landscapes: in the v2 Covertype run its island's diversity fell to 0.05 before promotion.

## How it did

PSO alone had the highest mean test score on the benchmark (90.93) and mean rank 5.25, level with EvoSynth. It was the best single optimizer on 6 of 12 tasks. EvoSynth showed no consistent compute difference against it: 0.76× on seeds 0–4 but 1.30× on seeds 5–9, neither significant.

## Corrections

In v1, PSO re-evaluated its seed particles before moving them, and when asked for fewer candidates than its swarm size it only ever moved the first particles (in the ablation, 30 of 40 particles never moved). Both were fixed in v2 ([Corrections and History](/results/history)).
