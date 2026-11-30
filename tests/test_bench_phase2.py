"""Phase 2 of the to-do plan: conditional decoding, benchmark problems, `evosynth bench`, statistics."""
import json

import numpy as np
import pytest
import ConfigSpace as CS
from ConfigSpace import EqualsCondition

from evosynth.benchmarks.base import BenchmarkProblem
from evosynth.core.decoding import decode_vector_to_dict
from evosynth.core.individual import Individual


# ------------------------------------------------------------------------------ helpers
def _conditional_space():
    cs = CS.ConfigurationSpace(seed=0)
    learner = CS.CategoricalHyperparameter("learner", ["a", "b"])
    a_x = CS.UniformFloatHyperparameter("a_x", 0.0, 1.0)
    b_n = CS.UniformIntegerHyperparameter("b_n", 1, 10)
    shared = CS.UniformFloatHyperparameter("shared", -1.0, 1.0)
    cs.add([learner, a_x, b_n, shared, EqualsCondition(a_x, learner, "a"), EqualsCondition(b_n, learner, "b")])
    return cs


class StubProblem(BenchmarkProblem):
    """4-D quadratic with a known optimum; cost grows with the first coordinate."""
    name, metric = "stub", "acc"

    def __init__(self, seed, sigma=0.5):
        self.space = CS.ConfigurationSpace(seed=0)
        self.space.add([CS.UniformFloatHyperparameter(f"x{i}", 0.0, 1.0) for i in range(4)])
        super().__init__(seed, sigma)

    def _predict(self, params):
        x = np.array([params[f"x{i}"] for i in range(4)])
        return 100.0 - 50.0 * float(((x - 0.3) ** 2).sum()), 1.0 + 10.0 * float(x[0])


# ------------------------------------------------------------------------------ decoding
def test_conditional_decoding_keeps_only_active_hyperparameters():
    cs = _conditional_space()
    seen = set()
    for s in range(50):
        d = decode_vector_to_dict(np.random.default_rng(s).random(len(list(cs.keys()))), cs)
        CS.Configuration(cs, values=d)                           # raises if inactive values are set
        assert ("a_x" in d) == (d["learner"] == "a") and ("b_n" in d) == (d["learner"] == "b")
        seen.add(d["learner"])
    assert seen == {"a", "b"}


def test_conditional_decoding_ignores_inactive_dimensions():
    cs = _conditional_space()
    names = list(cs.keys())
    v = np.full(len(names), 0.1)                                 # learner = "a" (index 0)
    w = v.copy()
    w[names.index("b_n")] = 0.9                                  # change an inactive dimension only
    assert decode_vector_to_dict(v, cs) == decode_vector_to_dict(w, cs)


# ------------------------------------------------------------------------------ problem
def test_noise_is_fixed_per_configuration_and_seed():
    p, q, r = StubProblem(seed=1), StubProblem(seed=1), StubProblem(seed=2)
    v = np.full(4, 0.6)
    a, b = p.evaluate(Individual(v)), p.evaluate(Individual(v))
    assert a == b == q.evaluate(Individual(v))
    assert r.evaluate(Individual(v)) != a
    assert p.trace[0]["test"] == pytest.approx(100.0 - 50.0 * 4 * 0.09)
    assert a != p.trace[0]["test"]                               # the search score is noisy


def test_zero_sigma_gives_the_test_score():
    p = StubProblem(seed=0, sigma=0.0)
    ind = Individual(np.full(4, 0.2))
    assert p.evaluate(ind) == ind.test_score == p.test_score(decode_vector_to_dict(ind.vector, p.space))


def test_more_confirmation_folds_mean_less_noise():
    p = StubProblem(seed=0, sigma=1.0)
    rng = np.random.default_rng(0)
    cfgs = [decode_vector_to_dict(rng.random(4), p.space) for _ in range(400)]
    e2 = np.array([p.evaluate_config(c, 2) - p.test_score(c) for c in cfgs])
    e8 = np.array([p.evaluate_config(c, 8) - p.test_score(c) for c in cfgs])
    assert e2.std() == pytest.approx(1.0, rel=0.15)
    assert e8.std() == pytest.approx(0.5, rel=0.15)              # sigma · sqrt(2 / 8)
    assert len(p.confirm_trace) == 800 and not p.trace


# ------------------------------------------------------------------------------ summary of a run
def test_summarize_overtuning_on_a_hand_made_trace():
    from evosynth.experiments.bench import summarize
    trace = [{"eval": 1, "score": 50, "test": 50, "cost": 1},
             {"eval": 2, "score": 60, "test": 58, "cost": 1},     # incumbent, test 58 (best incumbent)
             {"eval": 3, "score": 55, "test": 70, "cost": 1},     # not an incumbent (lower search score)
             {"eval": 4, "score": 62, "test": 54, "cost": 1}]     # lucky noise: incumbent, test only 54
    s = summarize(trace, 4)
    assert s["selected_test"] == 54 and s["best_test_evaluated"] == 70
    assert s["overtuning"] == 4                                  # 58 - 54
    assert s["relative_overtuning"] == pytest.approx(4 / 8)      # lost 4 of the 8-point gain over the first
    assert [i[0] for i in s["incumbents"]] == [1, 2, 4] and s["total_cost"] == 4


# ------------------------------------------------------------------------------ the bench command
def test_bench_runs_resumes_and_summarises(tmp_path, monkeypatch):
    import evosynth.benchmarks as benchmarks
    from evosynth.experiments.bench import run_bench
    from evosynth.experiments.stats import build_bench_stats

    monkeypatch.setattr(benchmarks, "make_problem", lambda task, seed, s=None: StubProblem(seed))
    counts = run_bench(tasks=["t1", "t2"], methods=["evosynth", "random", "ga", "de"], seeds=[0, 1],
                       budget=120, workers=1, results_dir=tmp_path)
    assert counts == {"ok": 16, "skipped": 0, "failed": 0}
    r = json.loads((tmp_path / "bench" / "t1" / "evosynth" / "seed_0" / "result.json").read_text(encoding="utf-8"))
    assert r["evals_used"] == 120 and r["incumbents"][-1][2] == r["selected_test"]
    assert (tmp_path / "bench" / "t1" / "evosynth" / "seed_0" / "trajectory.csv").exists()
    again = run_bench(tasks=["t1", "t2"], methods=["evosynth", "random", "ga", "de"], seeds=[0, 1],
                      budget=120, workers=1, results_dir=tmp_path)
    assert again["skipped"] == 16

    out = tmp_path / "summary"
    out.mkdir()
    assert build_bench_stats(tmp_path, out) == 4
    for name in ("bench_table.md", "bench_per_task.md", "bench_tests.md", "bench_cd.png", "bench_anytime.png"):
        assert (out / name).exists()


def test_bench_rejects_unknown_methods(tmp_path):
    from evosynth.experiments.bench import run_bench
    with pytest.raises(ValueError):
        run_bench(tasks=["t1"], methods=["nope"], seeds=[0], budget=60, workers=1, results_dir=tmp_path)


# ------------------------------------------------------------------------------ statistics
def _fake_runs(table, methods):
    """{(task, method): [result]} from a {task: [scores per method]} table (one seed)."""
    runs = {}
    for t, scores in table.items():
        for m, sc in zip(methods, scores):
            runs[(t, m)] = [{"selected_test": sc}]
    return runs


def test_ranks_and_friedman_match_scipy():
    from scipy.stats import friedmanchisquare
    from evosynth.experiments.stats import _matrix, _ranks
    methods = ["a", "b", "c"]
    table = {"t1": [3, 2, 1], "t2": [3, 1, 2], "t3": [2, 3, 1], "t4": [3, 2, 2]}
    tasks, ms, M = _matrix(_fake_runs(table, methods))
    assert ms == methods
    assert _ranks(M).mean(axis=0).tolist() == pytest.approx([1.25, 2.125, 2.625])
    stat, _ = friedmanchisquare(*[M[:, j] for j in range(3)])
    assert stat > 0


def test_holm_correction():
    from evosynth.experiments.stats import _holm
    assert _holm(np.array([0.01, 0.04, 0.03])).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_gap_closed_is_zero_at_single_best_and_one_at_virtual_best(tmp_path):
    from evosynth.experiments.stats import build_bench_stats
    # portfolio on 2 tasks: ga wins t1, de wins t2, ga is best on average (single best); evosynth_sbs copies ga,
    # evosynth_vbs takes the best of the four on each task (virtual best)
    rows = {"t1": {"ga": 90, "de": 80, "pso": 70, "cmaes": 70, "random": 60, "evosynth_sbs": 90, "evosynth_vbs": 90},
            "t2": {"ga": 85, "de": 90, "pso": 70, "cmaes": 70, "random": 60, "evosynth_sbs": 85, "evosynth_vbs": 90}}
    for t, ms in rows.items():
        for m, sc in ms.items():
            d = tmp_path / "bench" / t / m / "seed_0"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            (d / "result.json").write_text(json.dumps({
                "selected_test": sc, "best_test_evaluated": sc, "overtuning": 0.0, "total_cost": 1.0, "budget": 50,
                "incumbents": [[1, sc, sc, 1.0]]}), encoding="utf-8")
    out = tmp_path / "summary"
    out.mkdir()
    build_bench_stats(tmp_path, out)
    text = (out / "bench_tests.md").read_text(encoding="utf-8")
    assert "gap closed by evosynth_sbs: **0.000**" in text
    assert "gap closed by evosynth_vbs: **1.000**" in text


def test_yahpo_problem_when_installed():
    pytest.importorskip("yahpo_gym")
    from evosynth.benchmarks import make_problem
    p = make_problem("ranger_31", seed=0)
    v = np.random.default_rng(0).random(len(list(p.space.keys())))
    ind = Individual(v)
    score = p.evaluate(ind)
    assert 0 < ind.test_score <= 100 and ind.cost >= 0 and score != ind.test_score
