"""Phase 0 of the to-do plan: frozen results folders, results_v3 runner output, `evosynth compare`."""
import importlib.util
import json
from pathlib import Path

import pytest

from evosynth.experiments.compare import build_comparison, compare_rows
from evosynth.experiments.run_context import RunContext
from evosynth.experiments.summary import build_summary
from evosynth.paths import FROZEN_MARKER, PROJECT_ROOT, RESULTS_DIR, FrozenResultsError


def _freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / FROZEN_MARKER).write_text("frozen\n", encoding="utf-8")


def _fake_run(root, experiment, dataset, variant, result, seed=42):
    d = root / experiment / dataset / variant / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "result.json").write_text(json.dumps(result), encoding="utf-8")


def test_published_results_folder_is_frozen():
    assert (RESULTS_DIR / FROZEN_MARKER).exists()


def test_run_context_refuses_a_frozen_folder(tmp_path):
    _freeze(tmp_path)
    with pytest.raises(FrozenResultsError):
        with RunContext("search", "toy", "smoke", results_dir=tmp_path):
            pass
    assert not (tmp_path / "search").exists()          # nothing was created


def test_run_context_writes_to_an_unfrozen_folder(tmp_path):
    with RunContext("search", "toy", "smoke", results_dir=tmp_path) as run:
        run.write_result({"ok": True})
    assert (tmp_path / "search" / "toy" / "smoke").exists()


def test_summary_refuses_a_frozen_folder(tmp_path):
    _freeze(tmp_path)
    with pytest.raises(FrozenResultsError):
        build_summary(tmp_path)
    assert not (tmp_path / "summary").exists()


def _two_folders(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    refit = {"test_score": 90.0, "inference": {"single_row_ms": 4.0, "model_mb": 100.0}}
    _fake_run(before, "search", "covertype", "search_full",
              {"metric": "accuracy", "refit": refit, "search_seconds": 700.0})
    _fake_run(before, "baselines", "covertype", "random_search",
              {"metric": "accuracy", "test_score": 91.0, "search_seconds": 2500.0})
    _fake_run(after, "search", "covertype", "search_full",
              {"metric": "accuracy", "refit": {**refit, "test_score": 92.5}, "search_seconds": 600.0})
    _fake_run(after, "search", "covertype", "shared",
              {"metric": "accuracy", "refit": {**refit, "test_score": 91.5}, "search_seconds": 500.0})
    _freeze(before)
    return before, after


def test_compare_joins_before_and_after(tmp_path):
    before, after = _two_folders(tmp_path)
    rows = {r["method"]: r for r in compare_rows(before, after)}
    assert rows["EvoSynth (search_full)"]["test_before"] == 90.0
    assert rows["EvoSynth (search_full)"]["test_after"] == 92.5
    assert rows["EvoSynth (search_full)"]["search_s_after"] == 600.0
    assert rows["EvoSynth (shared)"]["test_before"] is None          # new variant: after only
    assert rows["Random Search"]["in_after"] is False                # baseline not re-run


def test_compare_writes_tables_and_carries_over_baselines(tmp_path):
    before, after = _two_folders(tmp_path)
    out = build_comparison(before, after)                            # before is frozen: only read
    assert out == after / "comparison"
    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| covertype | EvoSynth (search_full) | 90.00 | 92.50 | +2.50 |" in table
    ranking = (out / "ranking.md").read_text(encoding="utf-8")
    assert "| 1 | Random Search | 91.00 | EvoSynth (search_full) | 92.50 |" in ranking
    assert "Random Search (carried over)" in ranking
    assert not (before / "comparison").exists()


def _runner():
    spec = importlib.util.spec_from_file_location("run_experiments", PROJECT_ROOT / "tools" / "run_experiments.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_sends_every_job_to_the_results_folder(tmp_path):
    runner = _runner()
    jobs = runner.jobs("smoke", tmp_path)
    assert jobs
    for _, _, args in jobs:
        args = args() if callable(args) else args
        assert args[-2:] == ["--results-dir", str(tmp_path)]


def test_runner_defaults_to_results_v3():
    runner = _runner()
    _, _, args = runner.jobs("smoke")[0]
    assert Path(args[-1]) == PROJECT_ROOT / "results_v3"
