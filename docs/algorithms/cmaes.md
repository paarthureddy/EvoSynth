# CMA-ES

**Role:** fine-tuning correlated continuous dimensions with an adaptive search distribution.
**Code:** [`src/evosynth/optimizers/cmaes.py`](https://github.com/paarthureddy/EvoSynth/blob/main/src/evosynth/optimizers/cmaes.py), wrapping the `cma` library · constants in `[optimizers.cmaes]`.

## How it works

CMA-ES (Covariance Matrix Adaptation Evolution Strategy) samples candidates from a multivariate normal distribution N(**m**, σ² **C**) and, after each generation, moves the mean **m** toward the best samples, adapts the covariance **C** to the directions that worked, and adjusts the step size σ.

| Setting | Default | Meaning |
|---|---|---|
| `sigma0` | 0.25 | Initial step size in latent units |
| `min_popsize` | 4 | Minimum samples per generation (the generation size is max(4, island size)) |
| `default_mean` | 0.5 | Start mean when there is no seed population |

**Initialisation.** On the first `ask`, the distribution starts at the mean of the seed population (or 0.5 in every dimension), with bounds [0, 1], and draws its random numbers from the optimizer's own generator, so `cma` never reseeds NumPy from the clock.

**Buffering.** `ask(n)` hands out samples from the current generation one at a time; when the buffer is empty it asks `cma` for a full new generation. `tell` collects the results and calls `cma`'s update **exactly once per generation**, with only the samples that generation produced. A numerical failure is reported and the distribution restarts around the population mean.

**Seeds.** Seed individuals only set the starting mean and join the tracked population; they are never reported to `cma` as samples.

**Injection.** `inject` replaces the worst tracked members and restarts the distribution around the new population.

## Character

Adapting a full covariance over the d latent dimensions lets CMA-ES follow narrow, correlated valleys, which suits fine-tuning. It is heavier than the other three and prefers smooth landscapes; categorical dimensions (which are step functions after binning) do not suit it as well.

## How it did

CMA-ES alone ranked 7.5 of 18 on the benchmark (mean test 89.95): below DE and PSO, above every external tuner, including Nevergrad's CMA (8.33). In the v2 Covertype run, CMA-ES found the winning configuration inside the portfolio.

## Corrections

In v1, the seed individuals were reported to `cma` together with the first sampled generation. The second update of an iteration then failed, the error was swallowed, and the distribution was rarely updated at all. In v1 CMA-ES was credited with the Covertype winners at budgets 300 and 500 while it was barely adapting. Fixed in v2 ([Corrections and History](/results/history)).
