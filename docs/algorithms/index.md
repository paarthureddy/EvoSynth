# Optimizers

EvoSynth's portfolio has four optimizers. All live in `src/evosynth/optimizers/`, take their constants from `settings/optimizers.toml`, and work only on latent vectors in [0,1]<sup>d</sup>: they never see real hyperparameter values.

| | [GA](/algorithms/genetic-algorithm) | [PSO](/algorithms/particle-swarm) | [DE](/algorithms/differential-evolution) | [CMA-ES](/algorithms/cmaes) |
|---|---|---|---|---|
| Family | Evolutionary | Swarm | Evolutionary (vector differences) | Evolution strategy |
| Key constants | mutation p = 0.1, σ = 0.1 | w = 0.5, c<sub>1</sub> = c<sub>2</sub> = 1.5 | F = 0.8, CR = 0.7 | σ<sub>0</sub> = 0.25 |
| Uses fitness via | Tournament (size 2) | Personal and global bests | Trial against its own target | Weighted recombination |
| Memory across iterations | Population | Particles (position, velocity, personal best) and global best | Population | Mean, covariance, step size |
| Survivor selection | (μ+λ) elitism | Particle replacement | One-to-one | Distribution update |
| Typical role | Broad exploration | Fast exploitation | Robust exploration | Fine-tuning correlated dimensions |

## The ask/tell contract

```text
Controller                         Optimizer                 Evaluator
    │── tell(seed island) ─────────►│   first tell seeds it
    │                                │
    │── ask(n) ─────────────────────►│
    │◄──────────── n vectors in [0,1]^d
    │── evaluate in parallel ───────────────────────────────►│
    │◄─────────────────────────────────────────────── scores
    │── tell(evaluated individuals) ►│   update the search state
    │        … repeat …              │
    │── inject(elites or randoms) ──►│   replace the worst, keep state consistent
```

| Method | Contract |
|---|---|
| `ask(n)` | Return `n` vectors in [0,1]<sup>d</sup> |
| `tell(individuals)` | Absorb evaluated individuals. The **first** `tell` seeds the optimizer with an existing population |
| `inject(individuals)` | Replace the worst members with already-evaluated individuals (random injection, elite sharing) and keep internal state consistent |
| `.population` | The current members, best first, at most `pop_size` |
| `.rng` | The optimizer's own random generator, derived from `run.seed` |

Fitness is maximised. All randomness comes from `self.rng`, so runs are reproducible. The controller depends on nothing else, which is why a new optimizer can join the portfolio ([Adding an Optimizer](/developer/adding-optimizer)).

## Corrections made after the panel review

Three of the four optimizers had bugs in the first version, fixed in v2 ([Corrections and History](/results/history)):

* **CMA-ES** reported its seed individuals to the `cma` library together with the first sampled generation, so most updates were refused and the error was swallowed: its distribution was rarely updated.
* **PSO** re-evaluated its seeds instead of moving them, wasting evaluations, and only ever moved the first particles when asked for fewer candidates than its swarm size.
* **DE** pooled parents and trials and kept the best, instead of comparing each trial with its own target (classic one-to-one selection), and its targets always restarted at the first members, so the rest of the population was never used as a target when it was asked for fewer candidates than its size.

## Baselines are not portfolio members

Nevergrad's NGOpt, DE, PSO and CMA, Optuna TPE, random search and FLAML run on the same space and evaluator for comparison only. See [Baselines](/algorithms/baselines).
