"""
Nevergrad optimizers as baselines (to-do plan Phase 3, N2).

Nevergrad (Meta's gradient-free optimization library) runs over exactly the same search space as
EvoSynth. By default ([optimizers.nevergrad] parametrization = "typed") Nevergrad sees each
hyperparameter with its real type (categorical choice, log-scale or linear range, integer), and each
candidate is encoded back to the latent vector in [0, 1]^d that decodes to it, so the evaluator,
decoder and budget are identical for every method. With "array" Nevergrad sees the plain [0, 1]^d
array that EvoSynth sees (the pilot's setting; NGOpt then picks COBYLA on the 39-D space).

    NGOpt        Nevergrad's own optimizer selector: it picks an algorithm from the dimension, budget
                 and variable types. The closest existing method to EvoSynth's idea, hence the
                 strongest baseline.
    TwoPointsDE  Nevergrad's differential evolution
    PSO          Nevergrad's particle swarm
    CMA          Nevergrad's CMA-ES (via the same `cma` package EvoSynth uses)

Baselines only: these are not part of EvoSynth's portfolio. The class follows the ask/tell
shape of optimizers/base.py so it could be put into the portfolio later.

Needs the optional benchmark dependency nevergrad (installed in .venv/).
"""
from functools import lru_cache

import numpy as np

from evosynth.core.individual import Individual
from evosynth.seeding import derive_int

_PREDICT_OLD = "float(model.predict(trans(np.asarray(x, dtype=X[0].dtype).flatten()[None, :])))"
_PREDICT_NEW = "float(np.ravel(model.predict(trans(np.asarray(x, dtype=X[0].dtype).flatten()[None, :])))[0])"


@lru_cache(maxsize=None)
def _nevergrad():
    """Import nevergrad once, with a numpy 2.x shim.

    nevergrad 1.0.12's metamodel (used by some optimizers NGOpt picks, e.g. on 9-D spaces) converts a
    1-element prediction array with float(), which numpy >= 2.4 rejects. The shim recompiles that one
    function with the element taken explicitly; nothing else changes.
    """
    try:
        import nevergrad as ng
    except ImportError as e:
        raise ImportError("nevergrad is not installed: use the project's .venv "
                          "(.venv/Scripts/python -m evosynth ...)") from e
    import inspect
    import textwrap
    import warnings
    from nevergrad.optimization import metamodel, optimizerlib
    # COBYLA / line-search warnings ("Invalid MAXFUN", overflow in Brent steps) are expected and
    # harmless here; they would flood the console of every bench worker.
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy\.")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"scipy\.")
    warnings.filterwarnings("ignore", module=r"nevergrad\.")
    src = textwrap.dedent(inspect.getsource(metamodel.learn_on_k_best))
    if _PREDICT_OLD in src:
        exec(compile(src.replace(_PREDICT_OLD, _PREDICT_NEW), metamodel.__file__, "exec"), metamodel.__dict__)
        optimizerlib.learn_on_k_best = metamodel.learn_on_k_best
    return ng

# method name (bench / baselines) -> Nevergrad registry name
NEVERGRAD = {"ng_ngopt": "NGOpt", "ng_de": "TwoPointsDE", "ng_pso": "PSO", "ng_cma": "CMA"}


def typed_parametrization(search_space):
    """One Nevergrad parameter per hyperparameter, with its real type.

    Categorical -> Choice over the category indices; float -> Scalar, or Log when the range is
    log-scaled; integer -> the same with integer casting. Constants get no parameter. Inactive
    (conditional) hyperparameters still get a parameter; the decoder ignores them, as it ignores
    their latent coordinates.
    """
    import ConfigSpace.hyperparameters as CSH
    ng = _nevergrad()
    params = {}
    for name in search_space.keys():
        hp = search_space[name]
        if isinstance(hp, CSH.CategoricalHyperparameter):
            params[name] = ng.p.Choice(list(range(len(hp.choices))))
        elif isinstance(hp, (CSH.UniformFloatHyperparameter, CSH.UniformIntegerHyperparameter)):
            lo, hi = float(hp.lower), float(hp.upper)
            p = ng.p.Log(lower=lo, upper=hi) if hp.log else ng.p.Scalar(lower=lo, upper=hi)
            if isinstance(hp, CSH.UniformIntegerHyperparameter):
                p = p.set_integer_casting()
            params[name] = p
        elif not isinstance(hp, CSH.Constant):
            raise TypeError(f"typed Nevergrad parametrization: unsupported hyperparameter {type(hp).__name__}")
    return ng.p.Dict(**params)


def encode_typed(value, search_space):
    """Typed Nevergrad value {name: value} -> the latent vector in [0,1]^d that decodes to it."""
    import ConfigSpace.hyperparameters as CSH
    vec = []
    for name in search_space.keys():
        hp = search_space[name]
        if isinstance(hp, CSH.CategoricalHyperparameter):
            k = len(hp.choices)
            vec.append((int(value[name]) + 0.5) / k)              # centre of the category's bin
        elif isinstance(hp, CSH.Constant):
            vec.append(0.5)                                       # ignored by the decoder
        else:
            v = value[name]
            v = int(round(v)) if isinstance(hp, CSH.UniformIntegerHyperparameter) else float(v)
            v = min(max(v, hp.lower), hp.upper)
            vec.append(float(np.asarray(hp.to_vector(v)).ravel()[0]))
    return np.clip(np.array(vec, dtype=float), 0.0, 1.0)


class NevergradOptimizer:
    def __init__(self, ng_name, search_space, budget, seed_names=("nevergrad",), parametrization=None):
        ng = _nevergrad()
        self.ng_name = ng_name
        self.search_space = search_space
        self.dimensions = len(list(search_space.keys()))
        if parametrization is None:
            from evosynth.config import get_settings
            parametrization = get_settings().optimizers.nevergrad.parametrization
        self.parametrization = parametrization
        if parametrization == "typed":
            param = typed_parametrization(search_space)
        else:
            param = ng.p.Array(shape=(self.dimensions,), lower=0.0, upper=1.0)
        param.random_state = np.random.RandomState(derive_int(*seed_names, ng_name))
        self.opt = ng.optimizers.registry[ng_name](parametrization=param, budget=budget, num_workers=1)
        self._pending = []                       # asked candidates, in order, awaiting tell()

    def ask(self, num_samples):
        out = []
        for _ in range(num_samples):
            c = self.opt.ask()
            self._pending.append(c)
            if self.parametrization == "typed":
                out.append(encode_typed(c.value, self.search_space))
            else:
                out.append(np.clip(np.array(c.value, dtype=float), 0.0, 1.0))
        return out

    def tell(self, evaluated_individuals):
        """Individuals come back in the order they were asked (EvoSynth maximises; Nevergrad minimises)."""
        for ind in evaluated_individuals:
            c = self._pending.pop(0)
            self.opt.tell(c, -float(ind.fitness))

    def close(self):
        """Stop Nevergrad's background threads.

        Some optimizers NGOpt picks (e.g. COBYLA for 39-D / 500 evaluations) wrap a SciPy routine
        that runs in a background thread and waits for the next tell(). Nevergrad stops it only when
        the optimizer is garbage-collected, so a process that still holds the optimizer at exit
        would wait for that thread forever.
        """
        seen, stack = set(), [self.opt]
        while stack:
            obj = stack.pop()
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            thread = getattr(obj, "_messaging_thread", None)
            if thread is not None and hasattr(thread, "stop"):
                thread.stop()
            for v in getattr(obj, "__dict__", {}).values():
                if isinstance(v, (list, tuple)):
                    stack.extend(x for x in v if hasattr(x, "__dict__"))
                elif isinstance(v, dict):
                    stack.extend(x for x in v.values() if hasattr(x, "__dict__"))
                elif type(v).__module__.startswith("nevergrad.optimization"):
                    stack.append(v)

    def selected_algorithm(self):
        """For NGOpt: the name of the algorithm it chose (None for the others)."""
        inner = getattr(self.opt, "optim", None)
        return getattr(inner, "name", type(inner).__name__) if inner is not None else None


def run_nevergrad(method, evaluator, space, budget, seed_names=("baseline",)):
    """Sequential ask -> evaluate -> tell for `budget` evaluations. Returns (individuals, info)."""
    opt = NevergradOptimizer(NEVERGRAD[method], space, budget, seed_names=(*seed_names, method))
    individuals = []
    for _ in range(budget):
        vec = opt.ask(1)[0]
        ind = Individual(vec)
        ind.set_fitness(evaluator.evaluate(ind))
        ind.source_algorithm = method
        opt.tell([ind])
        individuals.append(ind)
    info = {"nevergrad_optimizer": NEVERGRAD[method], "ngopt_choice": opt.selected_algorithm(),
            "nevergrad_parametrization": opt.parametrization}
    opt.close()
    return individuals, info
