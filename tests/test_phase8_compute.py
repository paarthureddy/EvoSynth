"""Phase 8 claim check: per-task ERT and compute comparison (bench_compute.md) instead of pooled medians."""
import json
import math

import numpy as np


def _run(inc, total_cost, evals_used=100):
    return {"incumbents": inc, "total_cost": total_cost, "evals_used": evals_used}


def test_ert_counts_failed_runs_with_their_whole_budget():
    from evosynth.experiments.stats import ert
    runs = [_run([[1, 50, 50, 1.0], [10, 90, 90, 20.0]], 100.0),      # reaches 80 at eval 10, cost 20
            _run([[1, 50, 50, 1.0]], 100.0),                          # never reaches it: costs all 100
            _run([[5, 85, 85, 40.0]], 100.0)]                         # reaches it at eval 5, cost 40
    assert ert(runs, 80, "cost") == (20 + 100 + 40) / 2
    assert ert(runs, 80, "evals") == (10 + 100 + 5) / 2
    assert math.isinf(ert(runs, 99, "cost"))


def test_compare_per_task_geometric_mean_and_infinite_values():
    from evosynth.experiments.stats import compare_per_task
    a = [1.0, 2.0, 4.0, 1.0, 1.0, 1.0, float("inf")]
    b = [2.0, 4.0, 8.0, 2.0, 2.0, 2.0, 5.0]
    g, better, worse, n, p = compare_per_task(a, b)
    assert np.isclose(g, 0.5) and n == 6 and better == 6 and worse == 1     # inf counts as worse, not in ratio
    assert p is not None and p < 0.05
    g, better, worse, n, p = compare_per_task([1.0, 2.0], [2.0, 1.0])
    assert np.isclose(g, 1.0) and p is None                                  # too few tasks for a test


def test_bench_compute_table_is_written(tmp_path):
    from evosynth.experiments.stats import build_bench_stats
    for t in [f"t{i}" for i in range(6)]:
        for m, cost in (("evosynth", 50.0), ("de", 100.0), ("random", 200.0)):
            d = tmp_path / "bench" / t / m / "seed_0"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            (d / "result.json").write_text(json.dumps({
                "selected_test": 90.0, "best_test_evaluated": 90.0, "overtuning": 0.0, "total_cost": cost,
                "budget": 50, "evals_used": 50, "incumbents": [[1, 90.0, 90.0, cost / 10]]}), encoding="utf-8")
    out = tmp_path / "summary"
    out.mkdir()
    build_bench_stats(tmp_path, out)
    rows = (out / "bench_compute.csv").read_text(encoding="utf-8").splitlines()
    head = rows[0].split(",")
    r = next(x.split(",") for x in rows if x.startswith("total_cost,evosynth,de,"))
    assert r[head.index("ratio_geomean")] == "0.5000" and r[head.index("better")] == "6"
    md = (out / "bench_compute.md").read_text(encoding="utf-8")
    assert "## Total compute per run" in md and "## ERT in compute to the hard target" in md
