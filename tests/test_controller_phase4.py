"""Phase 4 of the to-do plan: rank normalisation, cost-aware reward, selection strategies, shared population."""
import io
import contextlib

import numpy as np
import pytest

from evosynth.config import load_config, set_settings


def _activate(*overrides, preset="search_demo"):
    cfg = load_config(preset=preset, overrides=["run.max_workers=1", *overrides])
    set_settings(cfg)
    return cfg


def _metrics(**cols):
    """{island: {fitness, speed, efficiency, diversity, trend}} from per-metric lists."""
    names = [f"I{i}" for i in range(len(next(iter(cols.values()))))]
    base = {m: [0.0] * len(names) for m in ("fitness", "speed", "efficiency", "diversity", "trend")}
    base.update(cols)
    return {n: {m: base[m][i] for m in base} for i, n in enumerate(names)}


# ------------------------------------------------------------------------------ 4.1 rank normalisation
def test_rank_mode_is_robust_to_an_outlier_island():
    from evosynth.engine.scoring import CompositeScoringEngine
    stats = _metrics(speed=[100.0, 2.0, 1.0, 0.0])               # one lucky jump
    _activate("composite.normalisation=minmax")
    mm = CompositeScoringEngine().calculate_scores(stats)
    _activate("composite.normalisation=rank")
    rk = CompositeScoringEngine().calculate_scores(stats)
    w = 0.25                                                      # speed weight
    other = 0.5 * (1 - w)                                         # every other metric ties -> tie_value
    assert mm["I1"] - mm["I2"] == pytest.approx(w * 0.01)        # min-max: squashed together
    assert rk["I1"] - rk["I2"] == pytest.approx(w / 3)           # ranks: evenly spaced
    assert rk["I0"] == pytest.approx(w + other) and rk["I3"] == pytest.approx(other)


def test_rank_mode_ties_and_small_groups():
    from evosynth.engine.scoring import CompositeScoringEngine
    _activate("composite.normalisation=rank")
    eng = CompositeScoringEngine()
    one = eng.calculate_scores(_metrics(fitness=[90.0]))
    assert one["I0"] == pytest.approx(0.5)                        # every metric gets tie_value
    two = eng.calculate_scores(_metrics(fitness=[90.0, 80.0]))
    assert two["I0"] - two["I1"] == pytest.approx(0.30)          # fitness weight · (1 − 0)
    tie = eng.calculate_scores(_metrics(fitness=[90.0, 90.0, 80.0]))
    assert tie["I0"] == tie["I1"] > tie["I2"]


def test_default_is_minmax():
    from evosynth.engine.scoring import CompositeScoringEngine
    _activate()
    assert CompositeScoringEngine().normalisation == "minmax"


# ------------------------------------------------------------------------------ 4.2 cost-aware reward
def test_per_cost_reward():
    from evosynth.engine.controller import DynamicOptimizer
    comp = {"A": 0.6, "B": 0.6, "C": 0.3}
    same = DynamicOptimizer._per_cost(comp, {k: {"cost_per_eval": 5.0} for k in comp})
    assert same == pytest.approx(comp)                            # equal costs: unchanged
    out = DynamicOptimizer._per_cost(comp, {"A": {"cost_per_eval": 1.0}, "B": {"cost_per_eval": 4.0},
                                            "C": {"cost_per_eval": 1.0}})
    assert out["A"] > out["B"]                                    # equal composite, cheaper wins
    assert out["A"] == pytest.approx(0.6 / 0.5) and out["B"] == pytest.approx(0.6 / 2.0)
    extreme = DynamicOptimizer._per_cost({"A": 0.5, "B": 0.5}, {"A": {"cost_per_eval": 1.0},
                                                                 "B": {"cost_per_eval": 1000.0}})
    assert extreme["A"] == pytest.approx(0.5 / 0.25)              # clipped at 4x / 0.25x


# ------------------------------------------------------------------------------ 4.3 selection
def test_selection_budgets():
    from evosynth.experiments.selection import reserved_evals, search_budget, strategy
    cfg = _activate()
    assert strategy(cfg) == "confirm_topk" and search_budget(500, cfg) == 500
    cfg = _activate("selection.strategy=confirm_in_budget")
    assert reserved_evals(cfg) == 13 and search_budget(500, cfg) == 487     # ceil(5 · 5 / 2)
    cfg = _activate("selection.enabled=false", "selection.strategy=confirm_in_budget")
    assert strategy(cfg) == "raw" and search_budget(500, cfg) == 500


def test_raw_best_report_refits_only_when_needed(toy_problem):
    from evosynth.core.individual import Individual
    from evosynth.core.decoding import decode_vector_to_dict
    from evosynth.experiments.selection import raw_best_report
    space, _ = toy_problem
    _activate()
    a, b = Individual(np.full(4, 0.2)), Individual(np.full(4, 0.8))
    a.fitness, b.fitness = 90.0, 80.0
    calls = []
    same = raw_best_report([a, b], space, decode_vector_to_dict(a.vector, space), 88.0, calls.append)
    assert same["selected_is_raw_best"] and same["raw_best_test_score"] == 88.0 and not calls
    diff = raw_best_report([a, b], space, decode_vector_to_dict(b.vector, space), 85.0, lambda c: 87.0)
    assert not diff["selected_is_raw_best"] and diff["raw_best_test_score"] == 87.0


def test_bench_selection_strategies():
    from evosynth.experiments.bench import select
    from test_bench_phase2 import StubProblem          # tests/ is on sys.path under pytest
    from evosynth.core.individual import Individual
    p = StubProblem(seed=0, sigma=2.0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        p.evaluate(Individual(rng.random(4)))
    raw = select(p, _activate("selection.strategy=raw"))
    best = max(p.trace, key=lambda r: r["score"])
    assert raw["selected_test"] == raw["raw_selected_test"] == round(best["test"], 4)
    conf = select(p, _activate())
    assert conf["selection_strategy"] == "confirm_topk" and 1 <= conf["selected_search_rank"] <= 5
    assert len(p.confirm_trace) == 5 and conf["confirm_cost"] > 0


# ------------------------------------------------------------------------------ 4.4 shared population
def _run_shared(toy_problem, *overrides, budget=200):
    from evosynth.engine.shared import SharedPopulationController, make_controller
    space, ev = toy_problem
    _activate("engine.population_mode=shared", *overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        opt = make_controller(space, ev, budget=budget)
        assert isinstance(opt, SharedPopulationController)
        best = opt.run()
    return opt, best


def test_shared_population_respects_budget_and_uses_every_algorithm(toy_problem):
    opt, best = _run_shared(toy_problem)
    assert opt.evals_used == len(opt.evaluated) == 200
    assert all(n > 0 for n in opt.algo_evals.values())
    assert sum(opt.algo_evals.values()) == 200 - opt.pop_size            # all but the initial population
    for h in opt.shares_history:
        n = sum(h["shares"].values())
        assert all(v >= max(1, round(0.1 * n)) for v in h["shares"].values())
    assert len(opt.population) == opt.pop_size
    assert best.fitness == max(i.fitness for i in opt.evaluated)


def test_shared_population_is_deterministic(toy_problem):
    a, _ = _run_shared(toy_problem)
    b, _ = _run_shared(toy_problem)
    assert [i.fitness for i in a.evaluated] == [i.fitness for i in b.evaluated]


def test_shared_population_is_mu_plus_lambda(toy_problem):
    opt, _ = _run_shared(toy_problem)
    top = sorted((i.fitness for i in opt.evaluated), reverse=True)[:opt.pop_size]
    assert sorted((i.fitness for i in opt.population), reverse=True) == pytest.approx(top)


def test_shared_shares_follow_survival(toy_problem):
    """An algorithm whose offspring keep surviving gets a larger share than one whose never do."""
    from evosynth.engine.shared import SharedPopulationController
    space, ev = toy_problem
    _activate("engine.population_mode=shared")
    opt = SharedPopulationController(space, ev, budget=200)
    opt.reward = {"GA": 0.9, "PSO": 0.0, "DE": 0.3, "CMAES": 0.3}
    opt.algo_evals = {"GA": 40, "PSO": 40, "DE": 40, "CMAES": 40}
    opt.evals_used = 200
    shares, _ = opt._shares(40)
    assert sum(shares.values()) == 40 and shares["GA"] > shares["DE"] > shares["PSO"] >= 4


def test_islands_remain_the_default(toy_problem):
    from evosynth.engine.controller import DynamicOptimizer
    from evosynth.engine.shared import SharedPopulationController, make_controller
    space, ev = toy_problem
    _activate()
    opt = make_controller(space, ev)
    assert type(opt) is DynamicOptimizer and not isinstance(opt, SharedPopulationController)
