"""
Confirm before select (Phase 3.7).

A search's best score is the maximum over many noisy cv_folds-fold estimates, so the
"winner" is partly the configuration that got the luckiest folds. Before the refit, the top_k
distinct configurations (by search score) are re-scored with confirm_folds-fold CV on the same
search rows, and the one with the best confirmed score is selected.

Strategies ([selection] strategy, to-do plan 4.3 / N6):
  raw                the best search score is selected (no confirmation)
  confirm_topk       confirmation as above; its fits are NOT counted in the search budget (default)
  confirm_in_budget  the same confirmation, but its fits are taken from the search budget: the search
                     gets budget − ceil(top_k · confirm_folds / cv_folds) evaluations ("search more or
                     confirm better" at equal cost)
enabled = false means raw (kept for older settings files).

Settings: [selection] enabled, strategy, top_k, confirm_folds, refit_raw_best (settings/evaluation.toml).
"""
import json
import math

from evosynth.config import get_settings
from evosynth.core.decoding import decode_vector_to_dict


def _key(cfg):
    return json.dumps(cfg, sort_keys=True, default=str)


def top_distinct(individuals, space, k):
    """The k best individuals whose decoded configurations differ, best first, as (ind, cfg)."""
    out, seen = [], set()
    for ind in sorted(individuals, key=lambda i: i.fitness, reverse=True):
        cfg = decode_vector_to_dict(ind.vector, space)
        key = _key(cfg)
        if key not in seen:
            seen.add(key)
            out.append((ind, cfg))
            if len(out) == k:
                break
    return out


def strategy(settings=None):
    s = (settings or get_settings()).selection
    return "raw" if not s.enabled else s.strategy


def reserved_evals(settings=None):
    """Search evaluations given up for confirmation under confirm_in_budget (0 otherwise)."""
    cfg = settings or get_settings()
    if strategy(cfg) != "confirm_in_budget":
        return 0
    s = cfg.selection
    return int(math.ceil(s.top_k * s.confirm_folds / cfg.evaluation.cv_folds))


def search_budget(budget, settings=None):
    """The number of search evaluations a method gets under the active selection strategy."""
    return int(budget) - reserved_evals(settings)


def same_config(a, b):
    return _key(a) == _key(b)


def confirm_best(evaluator, individuals, space, settings=None):
    """
    Returns (selected Individual, selected config, report). report is None when [selection] is
    disabled; otherwise a dict for result.json with every candidate's search and confirmed score.
    """
    cfg_all = settings or get_settings()
    s = cfg_all.selection
    best = max(individuals, key=lambda i: i.fitness)
    if strategy(cfg_all) == "raw":
        return best, decode_vector_to_dict(best.vector, space), None

    candidates = top_distinct(individuals, space, s.top_k)
    print(f"\n  [CONFIRM] Re-scoring the top {len(candidates)} distinct configurations with "
          f"{s.confirm_folds}-fold CV (not counted in the budget)...")
    rows = []
    for rank, (ind, cfg) in enumerate(candidates, 1):
        confirmed = evaluator.evaluate_config(cfg, s.confirm_folds)
        rows.append({"search_rank": rank, "search_score": float(ind.fitness),
                     "confirmed_score": float(confirmed), "source_algorithm": ind.source_algorithm,
                     "config": cfg})
        print(f"    #{rank}  search {ind.fitness:6.2f}%  ->  confirmed {confirmed:6.2f}%  "
              f"({cfg.get('model_type')}, fe={cfg.get('fe_strategy')}, by {ind.source_algorithm})")
    pick = max(range(len(rows)), key=lambda i: rows[i]["confirmed_score"])
    print(f"  [CONFIRM] Selected search rank #{rows[pick]['search_rank']} "
          f"(confirmed {rows[pick]['confirmed_score']:.2f}%).")
    report = {"strategy": strategy(cfg_all), "reserved_evals": reserved_evals(cfg_all),
              "top_k": s.top_k, "confirm_folds": s.confirm_folds, "selected_search_rank": pick + 1,
              "candidates": rows}
    return candidates[pick][0], candidates[pick][1], report


def raw_best_report(individuals, space, selected_cfg, selected_test, refit_test, settings=None):
    """
    result.json → "selection": the strategy, and the held-out test score of the raw-best configuration
    next to the selected one (refit_test(cfg) -> test score is called only if they differ and
    [selection] refit_raw_best is on).
    """
    cfg_all = settings or get_settings()
    best = max(individuals, key=lambda i: i.fitness)
    raw_cfg = decode_vector_to_dict(best.vector, space)
    same = same_config(raw_cfg, selected_cfg)
    rep = {"strategy": strategy(cfg_all), "reserved_evals": reserved_evals(cfg_all),
           "selected_is_raw_best": same, "raw_best_search_score": float(best.fitness),
           "selected_test_score": None if selected_test is None else float(selected_test),
           "raw_best_test_score": None}
    if same:
        rep["raw_best_test_score"] = rep["selected_test_score"]
    elif cfg_all.selection.refit_raw_best and selected_test is not None:
        try:
            rep["raw_best_test_score"] = float(refit_test(raw_cfg))
            rep["raw_best_config"] = raw_cfg
            print(f"  [SELECTION] raw-best configuration refitted: test {rep['raw_best_test_score']:.2f}% "
                  f"vs selected {selected_test:.2f}%")
        except Exception as e:                       # a failed extra refit never fails the run
            rep["raw_best_error"] = f"{type(e).__name__}: {e}"
    return rep
