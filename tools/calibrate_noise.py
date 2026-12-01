"""
Phase 1.3 of the to-do plan: measure how noisy a search score is on real data.

During a search every configuration is scored once with cv_folds-fold CV on ONE fixed fold split
(run.data_seed), so its score carries a fixed split error. This script measures that error: it
re-scores n_configs configurations (sampled from the 8-D search space with a fixed seed) with the
same cv_folds-fold CV under n_splits different fold shuffles, and reports the pooled standard
deviation across splits (in score points, i.e. % for accuracy / ROC AUC x 100).

The surrogate benchmarks (Phase 2) are noise-free; they add seeded Gaussian noise with this sigma
so that selection under noise (overtuning) can be measured on them.

    py -3.14 tools/calibrate_noise.py --datasets covertype,adult,poker_hand,higgs

Writes results_v3/calibration/noise_sigma.json (committed) and prints a table.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from evosynth.config import load_config, set_settings          # noqa: E402
from evosynth.core.decoding import decode_vector_to_dict        # noqa: E402
from evosynth.evaluators.tabular import TabularEvaluator        # noqa: E402
from evosynth.paths import RESULTS_V3_DIR, assert_writable      # noqa: E402


def split_scores(evaluator, params, folds, split_seed):
    """cv_folds-fold CV score (%) of one configuration on the fold split given by split_seed."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=split_seed)
    scores = [evaluator._fit_and_score(params, tr, va, fold_seed=i)
              for i, (tr, va) in enumerate(skf.split(evaluator.X, evaluator.y), 1)]
    return float(np.mean(scores)) * 100.0


def calibrate(dataset, n_configs, n_splits, subsample, workers, seed):
    settings = load_config()
    set_settings(settings)
    folds = settings.evaluation.cv_folds
    ev = TabularEvaluator(dataset, subsample_size=subsample, settings=settings)
    rng = np.random.default_rng(seed)
    configs = [decode_vector_to_dict(rng.random(len(list(ev.space.values()))), ev.space) for _ in range(n_configs)]
    split_seeds = [1000 + k for k in range(n_splits)]
    jobs = [(c, s) for c in range(n_configs) for s in split_seeds]
    t = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        flat = list(pool.map(lambda j: split_scores(ev, configs[j[0]], folds, j[1]), jobs))
    table = np.array(flat).reshape(n_configs, n_splits)
    per_config_sd = table.std(axis=1, ddof=1)
    return {
        "dataset": dataset, "metric": ev.metric, "cv_folds": folds, "search_rows": int(len(ev.y)),
        "n_configs": n_configs, "n_splits": n_splits, "config_seed": seed, "split_seeds": split_seeds,
        "sigma": round(float(np.sqrt(np.mean(per_config_sd ** 2))), 4),      # pooled SD across splits
        "sigma_median": round(float(np.median(per_config_sd)), 4),
        "sigma_max": round(float(per_config_sd.max()), 4),
        "score_range": [round(float(table.mean(axis=1).min()), 2), round(float(table.mean(axis=1).max()), 2)],
        "seconds": round(time.time() - t, 1),
        "models": [c.get("model_type") for c in configs],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--datasets", default="covertype,adult,poker_hand,higgs")
    ap.add_argument("--configs", type=int, default=20)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--subsample", type=int, default=10000, help="search rows (as in the v2 smoke run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="seed for sampling the configurations")
    a = ap.parse_args()

    out_dir = RESULTS_V3_DIR / "calibration"
    assert_writable(RESULTS_V3_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "noise_sigma.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for ds in a.datasets.split(","):
        r = calibrate(ds.strip(), a.configs, a.splits, a.subsample, a.workers, a.seed)
        results[r["dataset"]] = r
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"  [NOISE] {r['dataset']:<11} {r['metric']:<8} sigma {r['sigma']:.3f} "
              f"(median {r['sigma_median']:.3f}, max {r['sigma_max']:.3f}) over {r['n_configs']} configs x "
              f"{r['n_splits']} splits, scores {r['score_range']}, {r['seconds']:.0f} s", flush=True)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
