"""
Phase 5 experiment runner: runs a named plan of `evosynth` commands one after another.

    py -3.14 tools/run_experiments.py smoke            # the plan chosen for Phase 5
    py -3.14 tools/run_experiments.py core --dry-run   # list the jobs and what is already done

Plans (all use the same --subsample rows for every method's search, a subset of each dataset's
published search rows; see settings/datasets.toml and the EvoSynth-Bench release):

  smoke  seed 42: main comparison on Covertype and Adult; ablation CVGS-500 on Covertype;
         speed-up benchmark; NAS on Fashion-MNIST
  lean   seeds 42-44: main comparison on Covertype, HIGGS, Adult, Poker Hand; ablation CVGS-500
         with the tier-split ablation on Covertype; speed-up; NAS
  core   seeds 42-44: main comparison on all 7 tabular datasets; the rest as in lean

Main comparison, per dataset and seed (equal budgets):
  EvoSynth (preset search_full, 500 evaluations) -> Random Search (500) -> Optuna TPE (500)
  -> untuned defaults -> FLAML with the same wall time as that EvoSynth search.

Surrogate benchmark plans (to-do plan Phases 5-6; run with the project's .venv python, which has
yahpo-gym and nevergrad):

  v3-pilot   5 tasks x 3 seeds: EvoSynth (islands, shared, rank, per-cost), each EA alone, Nevergrad
             (NGOpt, DE, PSO, CMA), Random Search, Optuna TPE      (use --results-dir results_v3/pilot)

  v3-main      all 12 tasks x 5 seeds: the same methods, plus the Nevergrad baselines on the plain
               array parametrization (ng_*__array)                                (results_v3/)
  v3-ablation  12 tasks x 3 seeds: EvoSynth with one setting changed (weights x1.5 / x0.5, bandit c,
               swap margin, tier split, selection strategy) and Random Search's selection strategies,
               each paired with its default                            (--results-dir results_v3/ablation)
  v3-confirm-iso  12 tasks x seeds 5-9: DE and PSO alone, to compare with v3-confirm's EvoSynth
               runs on fresh seeds                                     (--results-dir results_v3/confirm)

    .venv/Scripts/python tools/run_experiments.py v3-pilot --results-dir results_v3/pilot

Real case study (Phase 6.3; seed 42, 10,000 search rows, 500 evaluations; .venv python for NGOpt):

  v3-real-before  Poker Hand, HIGGS: the v2-equivalent main comparison (no v2 run exists for them)
  v3-real-after   Covertype, Adult, Poker Hand, HIGGS: EvoSynth shared, EvoSynth without the
                  feature-engineering gene (nofe), Nevergrad NGOpt (REAL_VARIANTS)

Output folder: --results-dir (default results_v3/). results/ holds the v2 runs published on
Zenodo v2.1.0 and is frozen (results/FROZEN.md), so the runner can no longer write there.

A job whose run folder already says status "completed" is skipped, so the runner can be stopped
(Ctrl+C) and started again; an interrupted ablation or Optuna study resumes from its checkpoint,
any other interrupted run starts over. Progress is appended to <results-dir>/runner.log. When the
plan is finished, `evosynth summary` builds <results-dir>/summary/.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from evosynth.experiments.run_context import run_path   # noqa: E402
from evosynth.paths import RESULTS_V3_DIR, assert_writable   # noqa: E402

SUBSAMPLE = 10000          # search rows for every method (user choice for Phase 5)
BUDGET = 500               # EvoSynth search_full; Random Search / Optuna get the same number of evaluations
WORKERS = 8                # parallel evaluation threads for the ablation (settings default is 2)

PLANS = {
    "smoke": {"seeds": [42], "datasets": ["covertype", "adult"], "splits": "stratified"},
    "lean": {"seeds": [42, 43, 44], "datasets": ["covertype", "higgs", "adult", "poker_hand"],
             "splits": "stratified,random,elite"},
    "core": {"seeds": [42, 43, 44], "datasets": ["covertype", "higgs", "adult", "airlines", "poker_hand",
                                                  "miniboone", "jannis"], "splits": "stratified,random,elite"},
    # Phase 6.3 real case study, seed 42, 10,000 search rows, 500 evaluations (as v2).
    # before: Poker Hand and HIGGS have no v2 run, so they get the v2-equivalent main comparison
    # (EvoSynth with the default settings, which are unchanged since v2, and the baselines).
    "v3-real-before": {"seeds": [42], "datasets": ["poker_hand", "higgs"], "parts": ["main"]},
    # after: the new variants on all four datasets (raw-best refit and inference cost are recorded in
    # every search's result.json). The new EvoSynth default joins REAL_VARIANTS once the main
    # surrogate study has chosen it.
    "v3-real-after": {"seeds": [42], "datasets": ["covertype", "adult", "poker_hand", "higgs"],
                      "parts": ["variants", "ngopt"]},
}

# EvoSynth variants of the real case study: run-folder name -> --set overrides
REAL_VARIANTS = {
    "cost": ["bandit.reward=composite_per_cost"],          # the new EvoSynth default (user, 2026-11-30)
    "shared": ["engine.population_mode=shared"],
    "nofe": ['search_space.tabular.fe_strategies=["none"]'],
    # one evaluation thread, like Random Search / Optuna / NGOpt, so wall-clock search time is comparable
    # (Phase 7 limitation; same settings as "cost" otherwise, so the selected model should be identical)
    "cost_seq": ["bandit.reward=composite_per_cost", "run.max_workers=1"],
}


# Surrogate benchmark plans: one `evosynth bench` call per EvoSynth variant (the bench command skips
# completed runs itself). Variant name -> --set overrides.
BENCH_VARIANTS = {
    "default": [],
    "shared": ["engine.population_mode=shared"],
    "rank": ["composite.normalisation=rank"],
    "cost": ["bandit.reward=composite_per_cost"],
}
# Ablations (to-do plan 6.2, N8). Composite weights: one weight x1.5 or x0.5, the other four rescaled
# proportionally so the five still sum to 1.
WEIGHTS = {"fitness": 0.30, "speed": 0.25, "efficiency": 0.15, "diversity": 0.15, "trend": 0.15}


def _weight_variant(name, factor):
    new = WEIGHTS[name] * factor
    rest = (1.0 - new) / (1.0 - WEIGHTS[name])
    return [f"composite.{k}={(new if k == name else v * rest):.6f}" for k, v in WEIGHTS.items()]


ABLATION_VARIANTS = {
    **{f"w_{k}_{tag}": _weight_variant(k, f) for k in WEIGHTS for tag, f in (("up", 1.5), ("down", 0.5))},
    **{f"c_{c}": [f"bandit.c={c}"] for c in ("0.03", "0.3", "1.0")},
    **{f"swap_{m}": [f"safeguards.swap_margin={m}"] for m in ("0.05", "0.20")},
    **{f"tier_{t}": [f"engine.tier_split={t}"] for t in ("random", "elite")},
    **{f"sel_{x}": [f"selection.strategy={x}"] for x in ("raw", "confirm_in_budget")},
}
BENCH_VARIANTS.update(ABLATION_VARIANTS)
BENCH_VARIANTS["cost_tier_random"] = BENCH_VARIANTS["cost"] + ["engine.tier_split=random"]

BENCH_BASELINES = ["ga", "pso", "de", "cmaes", "ng_ngopt", "ng_de", "ng_pso", "ng_cma", "random", "optuna_tpe"]
# Extra runs of baseline methods under a variant: name -> (methods, overrides). ng_array: the Nevergrad
# baselines on the plain [0,1]^d array (the default is the typed parametrization; neither is uniformly
# better in the pilot check, so both run and the paper reports each method's better one).
BENCH_EXTRAS = {
    "ng_array": (["ng_ngopt", "ng_de", "ng_pso", "ng_cma"], ["optimizers.nevergrad.parametrization=array"]),
    "random_default": (["random"], []),
    "iso_default": (["de", "pso"], []),
    "random_sel_raw": (["random"], ["selection.strategy=raw"]),
    "random_sel_confirm_in_budget": (["random"], ["selection.strategy=confirm_in_budget"]),
}
ALL_TASKS = ["super_14", "super_300", "super_375", "super_1475", "super_1501", "super_40975",
             "xgboost_1480", "xgboost_40978", "xgboost_40982", "ranger_31", "ranger_334", "ranger_41027"]
BENCH_PLANS = {
    # v3-pilot ran before task screening; xgboost_1493 has since been dropped from [benchmarks.tasks]
    "v3-pilot": {"tasks": ["super_14", "super_375", "super_40975", "xgboost_1493", "ranger_334"],
                 "seeds": [0, 1, 2], "variants": ["default", "shared", "rank", "cost"]},
    # Phase 6 main surrogate study: every task in [benchmarks.tasks], 5 seeds
    "v3-main": {"tasks": ALL_TASKS, "seeds": [0, 1, 2, 3, 4], "variants": ["default", "shared", "rank", "cost"],
                "extras": ["ng_array"]},
    # Confirmation of the one ablation finding picked out after looking (random tier split, 9/0/3 on
    # seeds 0-2), on FRESH seeds 5-9, fixed before running (plans/paper-notes.md, "Confirmation run").
    "v3-confirm": {"tasks": ALL_TASKS, "seeds": [5, 6, 7, 8, 9],
                   "variants": ["default", "tier_random", "cost", "cost_tier_random"], "baselines": False},
    # Phase 8 replication (fixed in plans/paper-notes.md before running): DE and PSO alone on the fresh
    # seeds 5-9, so the cost-aware EvoSynth runs of v3-confirm can be compared with them.
    "v3-confirm-iso": {"tasks": ALL_TASKS, "seeds": [5, 6, 7, 8, 9], "variants": [],
                       "extras": ["iso_default"], "baselines": False},
    # Phase 6.2 ablations, run into their own folder (--results-dir results_v3/ablation) so they do not
    # enter the main ranking: EvoSynth with one setting changed, paired with the default EvoSynth and
    # Random Search runs (identical to v3-main's seeds 0-2). Islands vs shared and our EAs vs Nevergrad
    # come from v3-main.
    "v3-ablation": {"tasks": ALL_TASKS, "seeds": [0, 1, 2], "variants": ["default", *ABLATION_VARIANTS],
                    "extras": ["random_default", "random_sel_raw", "random_sel_confirm_in_budget"],
                    "baselines": False},
}


def bench_jobs(plan, root):
    p = BENCH_PLANS[plan]
    common = ["--tasks", ",".join(p["tasks"]), "--seeds", ",".join(map(str, p["seeds"])), "--results-dir", str(root)]
    out = []
    if p.get("baselines", True):
        out.append((f"bench baselines ({len(BENCH_BASELINES)} methods)", None,
                    ["bench", "--methods", ",".join(BENCH_BASELINES)] + common))
    for v in p["variants"]:
        sets = [x for o in BENCH_VARIANTS[v] for x in ("--set", o)]
        out.append((f"bench evosynth [{v}]", None,
                    ["bench", "--methods", "evosynth"] + ([] if v == "default" else ["--variant", v]) + sets + common))
    for name in p.get("extras", []):
        methods, overrides = BENCH_EXTRAS[name]
        sets = [x for o in overrides for x in ("--set", o)]
        variant = name.split("_", 1)[1]                  # ng_array -> array, random_sel_raw -> sel_raw
        vflag = [] if variant == "default" else ["--variant", variant]
        out.append((f"bench {','.join(methods)} [{variant}]", None,
                    ["bench", "--methods", ",".join(methods)] + vflag + sets + common))
    return out


def _evosynth_seconds(dataset, seed, root):
    """Wall time of the EvoSynth search for (dataset, seed), for FLAML's time budget."""
    path = Path(run_path("search", dataset, "search_full", seed, root)) / "result.json"
    try:
        return max(60, int(json.loads(path.read_text(encoding="utf-8"))["search_seconds"]))
    except (OSError, KeyError, ValueError):
        return None


def jobs(plan, root=RESULTS_V3_DIR):
    """(label, (experiment, dataset, variant, seed), args) for every job of a plan, writing under root."""
    p = PLANS[plan]
    parts = p.get("parts", ["main", "ablation", "speedup", "nas"])
    out = []
    for seed in p["seeds"]:
        s = ["--seed", str(seed)]
        for ds in p["datasets"]:
            sub = ["--dataset", ds, "--subsample", str(SUBSAMPLE)]
            if "variants" in parts:
                for v, overrides in REAL_VARIANTS.items():
                    sets = [x for o in overrides for x in ("--set", o)]
                    out.append((f"EvoSynth [{v}] {ds} s{seed}", ("search", ds, v, seed),
                                ["run", "--full", "--variant", v] + sub + s + sets))
            if "ngopt" in parts:
                out.append((f"Nevergrad NGOpt {ds} s{seed}", ("baselines", ds, "ng_ngopt", seed),
                            ["baselines", "--test", "ngopt", "--trials", str(BUDGET)] + sub + s))
            if "main" not in parts:
                continue
            out.append((f"EvoSynth search {ds} s{seed}", ("search", ds, "search_full", seed),
                        ["run", "--full"] + sub + s))
            out.append((f"Random Search {ds} s{seed}", ("baselines", ds, "random_search", seed),
                        ["baselines", "--test", "random", "--trials", str(BUDGET)] + sub + s))
            out.append((f"Optuna TPE {ds} s{seed}", ("baselines", ds, "optuna_tpe", seed),
                        ["baselines", "--test", "optuna", "--trials", str(BUDGET)] + sub + s))
            out.append((f"Untuned defaults {ds} s{seed}", ("baselines", ds, "defaults", seed),
                        ["baselines", "--test", "defaults", "--dataset", ds] + s))
            out.append((f"FLAML {ds} s{seed}", ("baselines", ds, "flaml", seed),
                        lambda ds=ds, seed=seed, s=s: ["baselines", "--test", "flaml", "--dataset", ds, "--time-budget",
                                                       str(_evosynth_seconds(ds, seed, root) or 600)] + s))
        if "ablation" not in parts:
            continue
        out.append((f"Ablation CVGS-500 covertype s{seed}", ("ablation", "covertype", "CVGS-500", seed),
                    ["ablation", "--setup", "CVGS-500", "--dataset", "covertype", "--subsample", str(SUBSAMPLE),
                     "--max-workers", str(WORKERS), "--splits", p["splits"]] + s))
        out.append((f"Speed-up covertype s{seed}", ("speedup", "covertype", "default", seed),
                    ["speedup", "--dataset", "covertype", "--subsample", str(SUBSAMPLE)] + s))
        out.append((f"NAS fashion_mnist s{seed}", ("nas", "fashion_mnist", "default", seed), ["nas"] + s))
    out_dir = ["--results-dir", str(root)]
    return [(label, where, (lambda a=args: a() + out_dir) if callable(args) else args + out_dir)
            for label, where, args in out]


def _done(where, root):
    if where is None:                      # bench jobs: the bench command skips completed runs itself
        return False
    experiment, dataset, variant, seed = where
    manifest = Path(run_path(experiment, dataset, variant, seed, root)) / "manifest.json"
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description="Run a plan of EvoSynth experiments (Phase 5).")
    ap.add_argument("plan", choices=sorted(PLANS) + sorted(BENCH_PLANS))
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and their status, run nothing")
    ap.add_argument("--results-dir", default=str(RESULTS_V3_DIR),
                    help="output folder for every job and the summary (default: results_v3/)")
    a = ap.parse_args()

    root = Path(a.results_dir).resolve()
    assert_writable(root)
    todo = bench_jobs(a.plan, root) if a.plan in BENCH_PLANS else jobs(a.plan, root)
    log = root / "runner.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        if not a.dry_run:
            with open(log, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    note(f"plan '{a.plan}': {len(todo)} jobs")
    for i, (label, where, args) in enumerate(todo, 1):
        if _done(where, root):
            note(f"[{i}/{len(todo)}] done already: {label}")
            continue
        if a.dry_run:
            note(f"[{i}/{len(todo)}] to run: {label}")
            continue
        args = args() if callable(args) else args
        note(f"[{i}/{len(todo)}] START {label}: evosynth {' '.join(args)}")
        t = time.time()
        code = subprocess.call([sys.executable, "-m", "evosynth"] + args, cwd=ROOT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # each run keeps its own run.log
        note(f"[{i}/{len(todo)}] {'OK  ' if code == 0 else f'FAILED (exit {code})'} {label} "
             f"in {(time.time() - t) / 60:.1f} min")
    if not a.dry_run:
        code = subprocess.call([sys.executable, "-m", "evosynth", "summary", "--results-dir", str(root)], cwd=ROOT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        note(f"summary {'built' if code == 0 else f'FAILED (exit {code})'}: {root / 'summary'}")


if __name__ == "__main__":
    main()
