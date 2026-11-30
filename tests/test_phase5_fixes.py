"""Fixes after the Phase 5 pilot: typed Nevergrad parametrization, hard target, gap-closed guard, plot styles."""
import json

import numpy as np
import pytest
import ConfigSpace as CS

from evosynth.config import load_config, set_settings


def _mixed_space():
    cs = CS.ConfigurationSpace(seed=0)
    cs.add([CS.CategoricalHyperparameter("learner", ["a", "b", "c"]),
            CS.UniformFloatHyperparameter("lr", 1e-4, 1.0, log=True),
            CS.UniformFloatHyperparameter("frac", 0.1, 1.0),
            CS.UniformIntegerHyperparameter("depth", 1, 20),
            CS.UniformIntegerHyperparameter("trees", 10, 2000, log=True),
            CS.Constant("fixed", "x")])
    return cs


# ------------------------------------------------------------------------------ typed Nevergrad
def test_typed_values_round_trip_through_the_decoder():
    pytest.importorskip("nevergrad")
    from evosynth.core.decoding import decode_vector_to_dict
    from evosynth.optimizers.external import encode_typed, typed_parametrization
    cs = _mixed_space()
    p = typed_parametrization(cs)
    assert set(p.value) == {"learner", "lr", "frac", "depth", "trees"}       # no parameter for the constant
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = p.spawn_child()
        c.set_standardized_data(rng.standard_normal(p.dimension))
        v = c.value
        d = decode_vector_to_dict(encode_typed(v, cs), cs)
        assert d["learner"] == ["a", "b", "c"][v["learner"]]
        assert d["lr"] == pytest.approx(v["lr"], rel=1e-6) and d["frac"] == pytest.approx(v["frac"], rel=1e-6)
        assert d["depth"] == v["depth"] and d["trees"] == v["trees"] and d["fixed"] == "x"


def test_parametrization_setting_and_runs():
    pytest.importorskip("nevergrad")
    from evosynth.optimizers.external import NevergradOptimizer, run_nevergrad
    from test_nevergrad_phase3 import Quadratic
    set_settings(load_config())
    p = Quadratic(4)
    assert NevergradOptimizer("CMA", p.space, 10).parametrization == "typed"      # the default
    for mode in ("typed", "array"):
        set_settings(load_config(overrides=[f"optimizers.nevergrad.parametrization={mode}"]))
        p = Quadratic(4)
        inds, info = run_nevergrad("ng_cma", p, p.space, 40)
        assert len(inds) == 40 and info["nevergrad_parametrization"] == mode
    set_settings(load_config())


def test_parametrization_is_validated():
    with pytest.raises(Exception):
        load_config(overrides=["optimizers.nevergrad.parametrization=bogus"])


# ------------------------------------------------------------------------------ statistics
def _write(tmp_path, rows, incumbents=None):
    for t, ms in rows.items():
        for m, sc in ms.items():
            d = tmp_path / "bench" / t / m / "seed_0"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            inc = (incumbents or {}).get((t, m), [[1, sc, sc, 1.0]])
            (d / "result.json").write_text(json.dumps({
                "selected_test": sc, "best_test_evaluated": sc, "overtuning": 0.0, "total_cost": 1.0, "budget": 50,
                "incumbents": inc}), encoding="utf-8")


def test_gap_closed_not_reported_without_complementarity(tmp_path):
    from evosynth.experiments.stats import build_bench_stats
    rows = {"t1": {"ga": 90, "de": 80, "pso": 70, "cmaes": 70, "random": 60, "evosynth": 85},
            "t2": {"ga": 90, "de": 80, "pso": 70, "cmaes": 70, "random": 60, "evosynth": 85}}
    _write(tmp_path, rows)
    out = tmp_path / "summary"
    out.mkdir()
    build_bench_stats(tmp_path, out)
    text = (out / "bench_tests.md").read_text(encoding="utf-8")
    assert "Gap closed is not reported" in text and "gap closed by evosynth:" not in text
    table = (out / "bench_table.csv").read_text(encoding="utf-8").splitlines()
    head = table[0].split(",")
    evo = next(r.split(",") for r in table if r.startswith("evosynth,"))
    assert evo[head.index("vs_best_isolated_wtl")] == "0/0/2"                    # ga beats it on both tasks


def test_hard_target_is_the_median_method(tmp_path):
    from evosynth.experiments.stats import build_bench_stats
    rows = {"t1": {"ga": 90, "de": 80, "random": 70, "evosynth": 85, "pso": 60}}
    # evosynth reaches 80 (the median method's score) at evaluation 30 and 85 at 40; random never does
    inc = {("t1", "evosynth"): [[1, 50, 50, 1.0], [30, 81, 80, 30.0], [40, 86, 85, 40.0]]}
    _write(tmp_path, rows, inc)
    out = tmp_path / "summary"
    out.mkdir()
    build_bench_stats(tmp_path, out)
    lines = (out / "bench_table.csv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    evo = next(r.split(",") for r in lines if r.startswith("evosynth,"))
    rnd = next(r.split(",") for r in lines if r.startswith("random,"))
    assert evo[head.index("evals_to_hard_median")] == "30" and evo[head.index("cost_to_hard_median")] == "30.0"
    assert rnd[head.index("hard_reached")] == "0/1"
    assert "Hard targets per task" in (out / "bench_tests.md").read_text(encoding="utf-8")


def test_plot_styles_are_distinct():
    from evosynth.experiments.stats import _style
    methods = ["cmaes", "de", "evosynth", "evosynth__cost", "evosynth__rank", "evosynth__shared", "ga",
               "ng_cma", "ng_de", "ng_ngopt", "ng_pso", "optuna_tpe", "pso", "random", "ng_cma__array",
               "ng_de__array", "ng_ngopt__array", "ng_pso__array"]
    st = _style(methods)
    keys = [(st[m]["color"], st[m]["ls"]) for m in methods]
    assert len(set(keys)) == len(methods)
    assert all(st[m]["ls"] == "-" for m in methods if m.startswith("evosynth"))
