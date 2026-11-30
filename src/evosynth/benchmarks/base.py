"""
BenchmarkProblem: a fast stand-in for TabularEvaluator (to-do plan Phase 2, N3).

The engine, the isolated optimizers and the baselines only call
    evaluate(individual) -> score           (the search score, maximised, in % points)
    evaluate_config(params, folds) -> score (confirm-before-select)
so a benchmark problem with these two methods runs every method unchanged.

Noise model ([benchmarks.noise]): the problem's prediction is noise-free and is the "test"
score. The score a method sees is test + e, with e ~ N(0, sigma_k) and
sigma_k = sigma · sqrt(search_folds / k) for a k-fold evaluation (k = search_folds in the
search). e is fixed per (run seed, task, decoded configuration, k), like the fixed fold split
of a real search: evaluating the same configuration twice gives the same score.

Every evaluation is recorded in order (self.trace: eval number, search score, test score,
cost), so the overtuning metric and the anytime statistics can be computed afterwards.
Confirmation evaluations are recorded separately (self.confirm_trace).
"""
import json
import threading
import zlib

import numpy as np

from evosynth.core.decoding import decode_vector_to_dict


def config_key(params):
    """Stable text key of a decoded configuration (floats rounded to 10 significant digits)."""
    def norm(v):
        if isinstance(v, (float, np.floating)):
            return float(f"{float(v):.10g}")
        if isinstance(v, np.generic):
            return v.item()
        return v
    return json.dumps({k: norm(v) for k, v in sorted(params.items())}, sort_keys=True, default=str)


def _crc(text):
    return zlib.crc32(str(text).encode("utf-8"))


class BenchmarkProblem:
    """Subclasses set self.space, self.name, self.metric and implement _predict(params) -> (score %, cost s)."""

    space = None
    name = "benchmark"
    metric = "acc"

    def __init__(self, seed, sigma, search_folds=2):
        self.seed = int(seed)
        self.sigma = float(sigma)
        self.search_folds = int(search_folds)
        self.dataset = self.name                 # selection / logging code reads evaluator.dataset
        self.failed_folds = 0
        self.trace = []                          # one dict per search evaluation, in order
        self.confirm_trace = []                  # confirmation evaluations (evaluate_config)
        self._lock = threading.Lock()

    # -- to implement ------------------------------------------------------------------
    def _predict(self, params):
        """Noise-free score (% points, maximised) and cost (seconds a real evaluation would take)."""
        raise NotImplementedError

    # -- engine interface ---------------------------------------------------------------
    def evaluate(self, individual):
        params = decode_vector_to_dict(individual.vector, self.space)
        test, cost = self._predict(params)
        score = test + self._noise(params, self.search_folds)
        individual.test_score, individual.cost = test, cost
        with self._lock:
            self.trace.append({"eval": len(self.trace) + 1, "score": score, "test": test, "cost": cost,
                               "params": params})
        return score

    def evaluate_config(self, params, folds):
        test, cost = self._predict(params)
        score = test + self._noise(params, folds)
        with self._lock:
            self.confirm_trace.append({"score": score, "test": test, "cost": cost * folds / self.search_folds,
                                       "folds": folds})
        return score

    def test_score(self, params):
        """Noise-free score of a decoded configuration (the benchmark's 'held-out test')."""
        return self._predict(params)[0]

    # -- noise ---------------------------------------------------------------------------
    def _noise(self, params, folds):
        if self.sigma <= 0:
            return 0.0
        sd = self.sigma * np.sqrt(self.search_folds / folds)
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, _crc(self.name), _crc(config_key(params)), int(folds)]))
        return float(rng.normal(0.0, sd))
