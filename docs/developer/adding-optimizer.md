# Adding an Optimizer

Any optimizer that implements the ask/tell interface can join the portfolio.

## 1. Implement `BaseOptimizer`

`BaseOptimizer` (`src/evosynth/optimizers/base.py`) gives your class `self.dimensions`, `self.population`, `self.pop_size` and its own seeded generator `self.rng`.

```python
from evosynth.optimizers.base import BaseOptimizer


class MyOptimizer(BaseOptimizer):
    def ask(self, n):
        """Return n candidate vectors in [0, 1]^d."""
        if len(self.population) < 2:
            return [self.rng.random(self.dimensions) for _ in range(n)]
        best = self.population[0].vector
        return [np.clip(best + self.rng.normal(0, 0.1, self.dimensions), 0, 1) for _ in range(n)]

    def tell(self, individuals):
        """Absorb evaluated individuals (ind.fitness is set); the first call seeds the optimizer."""
        self.population = sorted(self.population + list(individuals),
                                 key=lambda i: i.fitness, reverse=True)[:self.pop_size]

    # Override inject(individuals) if your optimizer keeps search state beyond self.population,
    # as PSO (particles) and CMA-ES (its distribution) do.
```

**Rules**

* Return vectors clipped to [0, 1].
* Keep `self.population` sorted best-first and at most `pop_size` long.
* Treat the first `tell` as a seed population.
* Draw all randomness from `self.rng`, never from `np.random`, so runs stay reproducible from `run.seed`.
* Put constants in `settings/optimizers.toml` under a new `[optimizers.<name>]` section.

## 2. Register it

1. Export it in `src/evosynth/optimizers/__init__.py`.
2. In `src/evosynth/engine/controller.py`, add a branch to `_make_optimizer`:

   ```python
   if algo_key == "MYOPT":
       return MyOptimizer(space, pop_size, rng=rng)
   ```
3. Add `"MYOPT"` to `self.algo_evals`, `self.cooldowns` and `self._algo_stats` in `DynamicOptimizer.__init__`.

## 3. Island mode: generalise the four-family assumptions

The tier logic currently assumes exactly four families:

* the tier split deals Tier 1 into **4** islands;
* promotion takes exactly 2 and keeps exactly 2 in Tier 1.

A fifth optimizer needs the island count (`TierManager(n_islands=…)`), the Tier 1 share and the promotion logic generalised, and `pop_size` large enough for five islands of at least 4 members.

## 4. Shared mode

The [shared-population mode](/concepts/shared-population) creates offspring per optimizer from one population (`engine/shared.py`), so a new optimizer also needs an offspring generator there: a function that, given the shared population and a count, returns that many child vectors. Shares and credit then work automatically.

## 5. Test it

Add a test in `tests/` on the toy objective (`DummyObjectiveFunction`), for example that the optimizer improves on random search over a few hundred evaluations and that the same seed gives the same result. See [Testing and Contributing](/developer/testing).
