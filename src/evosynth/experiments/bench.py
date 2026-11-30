"""
Surrogate benchmark runs (to-do plan Phase 2, N3). Command: `evosynth bench`.

    .venv/Scripts/python -m evosynth bench                      # every task × method × seed in settings
    .venv/Scripts/python -m evosynth bench --tasks super_14,ranger_31 --methods evosynth,random --seeds 0,1
    .venv/Scripts/python -m evosynth bench --methods evosynth --variant rank --set composite.normalisation=rank

Needs the benchmark dependencies (yahpo-gym, onnxruntime), installed in .venv/.

Every method sees the same problem (benchmarks/): the same latent [0,1]^d space and decoder,
the same noisy search score and the same budget. Runs go to
<results-dir>/bench/<task>/<method>[__<variant>]/seed_<k>/ (default results-dir: results_v3/)
with manifest.json, run.log, result.json (summary, incumbent trajectory, overtuning) and
trajectory.csv (every evaluation: search score, noise-free test score, cost). A completed run
folder is skipped, so the command can be stopped and started again.

Methods:
  evosynth            the EvoSynth controller (preset search_full; --set changes its settings)
  ga, pso, de, cmaes  one EvoSynth optimizer alone (the ablation's isolated runs)
  random              uniform random vectors in the latent space
  optuna_tpe          Optuna's TPE sampler over the latent space
  ng_ngopt            Nevergrad's NGOpt optimizer selector (records the algorithm it chose)
  ng_de, ng_pso, ng_cma   Nevergrad's TwoPointsDE, PSO and CMA (checks our own GA/PSO/DE/CMA-ES, Phase 3)

After the search, [selection] strategy picks the final configuration exactly as on real data
(confirm_topk by default: top 5 distinct configurations re-scored with 5-fold noise); the search
gets fewer evaluations under confirm_in_budget. result.json: selected_test (by the strategy),
raw_selected_test (best search score), and the overtuning of the raw incumbent trajectory.

Runs are spread over worker processes ([benchmarks] workers); each run is single-threaded.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from evosynth.config import get_settings, load_config, set_settings
from evosynth.core.individual import Individual
from evosynth.paths import RESULTS_V3_DIR, assert_writable
from evosynth.seeding import stream


# ------------------------------------------------------------------------------ methods
def _evosynth(problem, budget, s):
    from evosynth.engine.shared import make_controller          # islands or shared ([engine] population_mode)
    opt = make_controller(problem.space, problem, budget=budget, max_workers=1)
    best = opt.run()
    out = {"winning_algorithm": best.source_algorithm, "population_mode": s.engine.population_mode,
           "decisions": [d.get("action") for d in opt.decisions if d.get("action") != "Shares"]}
    if getattr(opt, "shares_history", None):
        out["evals_by_algorithm"] = dict(opt.algo_evals)
    return out


def _isolated(algo_key):
    def run(problem, budget, s):
        from evosynth.experiments.ablation import run_isolated_optimizer
        with tempfile.TemporaryDirectory() as tmp:            # always a fresh run (no resume)
            run_isolated_optimizer(algo_key, problem.space, problem, budget, s.experiments.ablation.pop_size,
                                   max_workers=1, ckpt_dir=tmp, checkpoint_interval=budget)
        return {}
    return run


def _random(problem, budget, s):
    rng = stream("baseline", "random_search")
    dims = len(list(problem.space.keys()))
    for _ in range(budget):
        problem.evaluate(Individual(rng.random(dims)))
    return {}


def _nevergrad(method):
    def run(problem, budget, s):
        from evosynth.optimizers.external import run_nevergrad
        _, info = run_nevergrad(method, problem, problem.space, budget, seed_names=("bench",))
        return info
    return run


def _optuna(problem, budget, s):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dims = len(list(problem.space.keys()))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=s.run.seed))
    study.optimize(lambda t: problem.evaluate(
        Individual(np.array([t.suggest_float(f"x_{i}", 0.0, 1.0) for i in range(dims)]))), n_trials=budget)
    return {}


METHODS = {
    "evosynth": _evosynth,
    "ga": _isolated("GA"), "pso": _isolated("PSO"), "de": _isolated("DE"), "cmaes": _isolated("CMAES"),
    "random": _random,
    "optuna_tpe": _optuna,
    "ng_ngopt": _nevergrad("ng_ngopt"), "ng_de": _nevergrad("ng_de"),
    "ng_pso": _nevergrad("ng_pso"), "ng_cma": _nevergrad("ng_cma"),
}


# ------------------------------------------------------------------------------ one run
def summarize(trace, budget):
    """Incumbent trajectory (by search score), final selection and overtuning of one run's trace.

    Overtuning (Schneider et al. 2025), with scores maximised: OT = max test over all incumbents
    so far − test of the final incumbent; relative OT = OT / (that max − test of the first
    incumbent), i.e. the share of the search's test improvement that was lost.
    """
    incumbents, best_score, cum_cost = [], -np.inf, 0.0
    for r in trace:
        cum_cost += r["cost"]
        if r["score"] > best_score:
            best_score = r["score"]
            incumbents.append([r["eval"], round(r["score"], 4), round(r["test"], 4), round(cum_cost, 2)])
    final = incumbents[-1]
    best_inc_test = max(i[2] for i in incumbents)
    gain = best_inc_test - incumbents[0][2]
    ot = best_inc_test - final[2]
    return {
        "evals_used": len(trace),
        "selected_score": final[1], "selected_test": final[2],
        "best_test_evaluated": round(max(r["test"] for r in trace), 4),
        "overtuning": round(ot, 4), "relative_overtuning": round(ot / gain, 4) if gain > 0 else 0.0,
        "total_cost": round(cum_cost, 2),
        "incumbents": incumbents,                  # [eval, search score, test score, cumulative cost]
    }


def select(problem, settings):
    """
    Apply [selection] strategy to a finished run (to-do plan 4.3): raw = the last incumbent; confirm_* =
    re-score the top_k distinct configurations (by search score) with confirm_folds-fold noise and take
    the best confirmed one. Returns the fields for result.json.
    """
    from evosynth.benchmarks.base import config_key
    from evosynth.experiments.selection import reserved_evals, strategy
    strat = strategy(settings)
    best = max(problem.trace, key=lambda r: r["score"])
    out = {"selection_strategy": strat, "reserved_evals": reserved_evals(settings),
           "raw_selected_test": round(best["test"], 4), "confirm_cost": 0.0}
    if strat == "raw":
        out["selected_test"] = out["raw_selected_test"]
        return out
    sel = settings.selection
    seen, cands = set(), []
    for r in sorted(problem.trace, key=lambda r: r["score"], reverse=True):
        key = config_key(r["params"])
        if key not in seen:
            seen.add(key)
            cands.append(r)
            if len(cands) == sel.top_k:
                break
    confirmed = [problem.evaluate_config(r["params"], sel.confirm_folds) for r in cands]
    pick = int(np.argmax(confirmed))
    out.update(selected_test=round(cands[pick]["test"], 4), selected_search_rank=pick + 1,
               confirm_cost=round(sum(c["cost"] for c in problem.confirm_trace), 2))
    return out


def run_folder_name(method, variant):
    return method if variant in (None, "", "default") else f"{method}__{variant}"


def _job(task, method, variant, seed, budget, overrides, results_dir):
    """One (task, method, seed) run in a worker process. Returns a short status tuple."""
    from evosynth.benchmarks import make_problem
    from evosynth.experiments.run_context import RunContext, run_path

    folder = run_folder_name(method, variant)
    manifest = Path(run_path("bench", task, folder, seed, results_dir)) / "manifest.json"
    try:
        if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed":
            return "skipped", task, folder, seed, None
    except (OSError, ValueError):
        pass
    s = load_config(preset="search_full", overrides=[f"run.seed={seed}", f"engine.budget={budget}", *overrides])
    set_settings(s)
    with contextlib.redirect_stdout(io.StringIO()):
        with RunContext("bench", task, folder, seed=seed, results_dir=results_dir) as run:
            from evosynth.experiments.selection import search_budget
            problem = make_problem(task, seed, s)
            t = time.time()
            extra = METHODS[method](problem, search_budget(budget, s), s) or {}
            seconds = time.time() - t
            selection = select(problem, s)
            res = {"task": task, "scenario": getattr(problem, "scenario", None),
                   "instance": getattr(problem, "instance", None), "method": method,
                   "variant": variant or "default", "overrides": list(overrides), "budget": budget,
                   "metric": problem.metric, "sigma": problem.sigma, "wall_seconds": round(seconds, 2),
                   **summarize(problem.trace, budget), **selection, **extra}
            with open(run.file("trajectory.csv"), "w", encoding="utf-8") as f:
                f.write("eval,score,test,cost\n")
                for r in problem.trace:
                    f.write(f"{r['eval']},{r['score']:.4f},{r['test']:.4f},{r['cost']:.3f}\n")
            run.write_result(res)
    return "ok", task, folder, seed, res["selected_test"]


# ------------------------------------------------------------------------------ command
def run_bench(tasks=None, methods=None, seeds=None, budget=None, variant=None, overrides=(), workers=None,
              results_dir=None):
    from evosynth.benchmarks import tasks as all_tasks
    s = get_settings()
    bs = s.benchmarks
    task_list = list(tasks or all_tasks(s))
    method_list = list(methods or METHODS)
    unknown = [m for m in method_list if m not in METHODS]
    if unknown:
        raise ValueError(f"unknown method(s) {unknown}; known: {sorted(METHODS)}")
    seed_list = list(bs.seeds if seeds is None else seeds)
    budget = int(bs.budget if budget is None else budget)
    results_dir = Path(results_dir or RESULTS_V3_DIR)
    assert_writable(results_dir)
    workers = int(bs.workers if workers is None else workers) or max(1, (os.cpu_count() or 2) - 1)

    jobs = [(t, m, variant, sd, budget, tuple(overrides), str(results_dir))
            for t in task_list for m in method_list for sd in seed_list]
    print(f"  [BENCH] {len(task_list)} tasks × {len(method_list)} methods × {len(seed_list)} seeds = "
          f"{len(jobs)} runs, budget {budget}, variant {variant or 'default'}, {workers} workers -> "
          f"{results_dir / 'bench'}", flush=True)
    start, done, counts = time.time(), 0, {"ok": 0, "skipped": 0, "failed": 0}

    def report(status, label):
        nonlocal done
        done += 1
        counts[status] += 1
        if status == "failed" or done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
            print(f"  [BENCH] {done}/{len(jobs)} ({counts['ok']} ok, {counts['skipped']} skipped, "
                  f"{counts['failed']} failed) {time.time() - start:.0f}s  {label}", flush=True)

    if workers == 1:
        for j in jobs:
            try:
                report(_job(*j)[0], "")
            except Exception as e:
                report("failed", f"{j[:2]} seed {j[3]}: {type(e).__name__}: {e}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_job, *j): j for j in jobs}
            for f in as_completed(futures):
                j = futures[f]
                try:
                    report(f.result()[0], "")
                except Exception as e:
                    report("failed", f"{j[:2]} seed {j[3]}: {type(e).__name__}: {e}")
    print(f"  [BENCH] finished in {(time.time() - start) / 60:.1f} min: {counts}", flush=True)
    return counts
