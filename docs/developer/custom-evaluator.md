# Custom Evaluator

Tune any model, loss or simulator with EvoSynth by writing an evaluator.

## The contract

An evaluator needs two things:

* a `.space` attribute: a `ConfigSpace.ConfigurationSpace`;
* an `evaluate(individual) → float` method: higher is better, conventionally a percentage.

```python
import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from evosynth.core.decoding import decode_vector_to_dict


class SVMEvaluator:
    def __init__(self, X, y):
        self.X, self.y = X, y
        self.space = CS.ConfigurationSpace()
        self.space.add([
            CSH.UniformFloatHyperparameter("C", 1e-3, 1e3, log=True),
            CSH.UniformFloatHyperparameter("gamma", 1e-4, 1e1, log=True),
            CSH.CategoricalHyperparameter("kernel", ["rbf", "poly", "sigmoid"]),
        ])

    def evaluate(self, individual) -> float:
        params = decode_vector_to_dict(individual.vector, self.space)   # bins categoricals, scales the rest
        model = SVC(**params)
        return 100 * cross_val_score(model, self.X, self.y, cv=2, n_jobs=1).mean()
```

## Running it

```python
from sklearn.datasets import load_digits
from evosynth.engine.shared import make_controller
from evosynth.core.decoding import decode_vector_to_dict

X, y = load_digits(return_X_y=True)
ev = SVMEvaluator(X, y)
opt = make_controller(ev.space, ev, budget=300, pop_size=40)
best = opt.run()
print(best.fitness, decode_vector_to_dict(best.vector, ev.space))
```

`make_controller` returns the island or shared-population controller according to `[engine] population_mode`.

## Rules

* **Decode with `decode_vector_to_dict`.** It bins categorical dimensions and scales numeric ones exactly as EvoSynth's own evaluators do.
* **Be thread-safe.** `evaluate` is called from a thread pool (`run.max_workers` threads). Do not share mutable state without a lock.
* **Use one thread per model** (`n_jobs=1`), or set `run.max_workers=1` and let the model use all cores.
* **Return a bounded score.** The composite reward normalises across islands, but a score of `inf` or `nan` breaks the ranking; return 0 for failures.
* **Be deterministic for a given seed** if you want runs to be reproducible: seed your model from `evosynth.seeding` or from the configuration.

## Optional: confirm before select

To use [confirm-before-select](/concepts/selection), add `evaluate_config(params, folds) → float`, which scores already-decoded parameters with the given number of CV folds. Without it, select the raw best from `opt.evaluated` yourself.

## Optional: report a cost

If your evaluator can say how expensive an evaluation was (for example predicted training seconds), the cost-aware reward will use it instead of measured time. See how `BenchmarkProblem` records `cost` in [Benchmark Problems](/reference/benchmarks).
