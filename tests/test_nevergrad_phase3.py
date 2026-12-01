"""Phase 3 of the to-do plan: Nevergrad baselines (run in .venv, where nevergrad is installed)."""
import threading

import numpy as np
import pytest
import ConfigSpace as CS

from evosynth.benchmarks.base import BenchmarkProblem


class Quadratic(BenchmarkProblem):
    name, metric = "quad", "acc"

    def __init__(self, dims, seed=0):
        self.space = CS.ConfigurationSpace(seed=0)
        self.space.add([CS.UniformFloatHyperparameter(f"x{i}", 0.0, 1.0) for i in range(dims)])
        super().__init__(seed, sigma=0.0)

    def _predict(self, params):
        x = np.array(list(params.values()))
        return 100.0 - float(((x - 0.3) ** 2).sum()), 1.0


def test_baselines_all_excludes_ngopt():
    from evosynth.experiments.baselines import BASELINE_TESTS, _IN_ALL
    assert "ngopt" in BASELINE_TESTS and "ngopt" not in _IN_ALL


def test_bench_registers_the_nevergrad_methods():
    from evosynth.experiments.bench import METHODS
    assert {"ng_ngopt", "ng_de", "ng_pso", "ng_cma"} <= set(METHODS)


@pytest.mark.parametrize("method", ["ng_ngopt", "ng_de", "ng_pso", "ng_cma"])
def test_nevergrad_is_deterministic_and_respects_the_budget(method):
    pytest.importorskip("nevergrad")
    from evosynth.optimizers.external import run_nevergrad
    runs = []
    for _ in range(2):
        p = Quadratic(8)
        inds, info = run_nevergrad(method, p, p.space, 60)
        assert len(inds) == len(p.trace) == 60
        assert all(0.0 <= v <= 1.0 for i in inds for v in i.vector)
        runs.append([i.fitness for i in inds])
    assert runs[0] == runs[1]
    assert max(runs[0]) > runs[0][0]                       # it improves on the first point


def test_ngopt_background_thread_is_stopped():
    """NGOpt picks a thread-based SciPy optimizer (COBYLA) on 39-D / 500 evaluations; close() must stop it."""
    pytest.importorskip("nevergrad")
    from evosynth.optimizers.external import run_nevergrad
    p = Quadratic(39)
    _, info = run_nevergrad("ng_ngopt", p, p.space, 500)
    assert info["ngopt_choice"]
    for t in threading.enumerate():
        if type(t).__name__ == "_MessagingThread":
            t.join(timeout=5)
            assert not t.is_alive()


def test_metamodel_shim_on_a_small_space():
    """On 9-D NGOpt uses a polynomial metamodel that fails under numpy 2.4 without the shim."""
    pytest.importorskip("nevergrad")
    from evosynth.optimizers.external import run_nevergrad
    p = Quadratic(9)
    inds, _ = run_nevergrad("ng_ngopt", p, p.space, 300)
    assert len(inds) == 300
