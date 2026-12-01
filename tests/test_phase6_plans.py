"""Phase 6 of the to-do plan: experiment plans (main study, ablations, real case study) and the ablation table."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(scope="module")
def runner():
    import run_experiments
    return run_experiments


def test_main_plan_covers_the_whole_suite(runner):
    from evosynth.config import load_config
    assert set(runner.ALL_TASKS) == set(load_config().benchmarks.tasks.to_dict())
    labels = [j[0] for j in runner.bench_jobs("v3-main", "x")]
    assert labels[0].startswith("bench baselines") and any("[array]" in label for label in labels)


def test_ablation_settings_are_valid_and_weights_sum_to_one(runner):
    from evosynth.config import load_config
    for name, overrides in runner.ABLATION_VARIANTS.items():
        cfg = load_config(overrides=overrides)               # validation raises on a bad value
        if name.startswith("w_"):
            c = cfg.composite
            assert c.fitness + c.speed + c.efficiency + c.diversity + c.trend == pytest.approx(1.0, abs=1e-5)
    up = load_config(overrides=runner.ABLATION_VARIANTS["w_speed_up"]).composite
    assert up.speed == pytest.approx(0.375) and up.fitness / up.trend == pytest.approx(0.30 / 0.15)


def test_ablation_plan_has_paired_defaults_and_no_baselines(runner):
    jobs = runner.bench_jobs("v3-ablation", "x")
    labels = [j[0] for j in jobs]
    assert "bench evosynth [default]" in labels and "bench random [default]" in labels
    assert not any(label.startswith("bench baselines") for label in labels)
    default = next(j for j in jobs if j[0] == "bench evosynth [default]")[2]
    assert "--variant" not in default


def test_real_plans(runner):
    before = runner.jobs("v3-real-before", Path("x"))
    assert len(before) == 10 and {w[1] for _, w, _ in before} == {"poker_hand", "higgs"}
    after = runner.jobs("v3-real-after", Path("x"))
    variants = {(w[1], w[2]) for _, w, _ in after}
    for ds in ("covertype", "adult", "poker_hand", "higgs"):
        assert {(ds, "shared"), (ds, "nofe"), (ds, "ng_ngopt")} <= variants
    nofe = next(a for _, w, a in after if w[2] == "nofe")
    assert 'search_space.tabular.fe_strategies=["none"]' in nofe


def test_ablation_table(tmp_path):
    from evosynth.experiments.stats import build_bench_stats
    rows = {"t1": {"evosynth": 90, "evosynth__x": 91, "random": 80, "random__sel_raw": 79},
            "t2": {"evosynth": 85, "evosynth__x": 85.01, "random": 70, "random__sel_raw": 70}}
    for t, ms in rows.items():
        for m, sc in ms.items():
            d = tmp_path / "bench" / t / m / "seed_0"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            (d / "result.json").write_text(json.dumps({
                "selected_test": sc, "best_test_evaluated": sc, "overtuning": 0.0,
                "total_cost": 2.0 if m == "evosynth__x" else 1.0, "budget": 50,
                "incumbents": [[1, sc, sc, 1.0]]}), encoding="utf-8")
    out = tmp_path / "summary"
    out.mkdir()
    build_bench_stats(tmp_path, out)
    lines = (out / "bench_ablation.csv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    x = dict(zip(head, next(r.split(",") for r in lines if r.startswith("evosynth__x,"))))
    assert x["against"] == "evosynth" and float(x["delta_test_mean"]) == pytest.approx(0.505)
    assert x["wtl"] == "1/1/0" and float(x["delta_total_cost_pct"]) == pytest.approx(100.0)
    r = dict(zip(head, next(r.split(",") for r in lines if r.startswith("random__sel_raw,"))))
    assert r["against"] == "random" and r["wtl"] == "0/1/1"
