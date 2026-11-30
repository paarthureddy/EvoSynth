# Tests over 5 tasks and 14 methods

Friedman test on the seed-mean scores: chi² = 33.127, p = 0.001631.

Nemenyi critical difference (alpha 0.05): CD = 8.873 average-rank units (q = 3.354); see bench_cd.png.

Portfolio ['ga', 'pso', 'de', 'cmaes']: single best = **de** (mean normalised 0.984); virtual best (best of them per task) = 0.988.

Gap closed is not reported: virtual best − single best = 0.003 < 0.05 (the portfolio's algorithms are not complementary enough on these tasks for the ratio to be meaningful). See vs_best_isolated_wtl in bench_table.md instead.

Targets per task (Random Search's mean final test score): ranger_334 96.07, super_14 89.46, super_375 97.60, super_40975 98.79, xgboost_1493 100.00

Hard targets per task (median over methods of the mean final test score): ranger_334 98.55, super_14 90.55, super_375 97.96, super_40975 98.79, xgboost_1493 100.00

Definitions
  normalised score   per task: (score − lo) / (hi − lo), lo / hi = the worst / best method's seed mean
  target             per task: Random Search's mean final test score (if it ran; else the median method)
  hard target        per task: the median over all methods of their mean final test score (a level
                     half of the methods do not reach on average)
  evals / cost to target   first evaluation at which the incumbent's test score reaches the target,
                     and the summed evaluation cost (YAHPO: predicted training seconds) up to then;
                     medians over the runs that reach it; runs that never reach it are counted as
                     "not reached" (the reached column)
  confirm gain       mean over runs of (test score of the configuration the selection strategy picked −
                     test score of the raw best search score): > 0 means confirming helped
  gap closed         (EvoSynth − single best) / (virtual best − single best) on mean normalised scores,
                     portfolio = the isolated ga, pso, de, cmaes runs; 0 = no better than the one best
                     fixed algorithm, 1 = as good as picking the best algorithm per task (an oracle).
                     Reported only when virtual best − single best >= MIN_GAP (0.05): below that the
                     portfolio has too little complementarity and the ratio divides by ~0
  vs best isolated   per task, win/tie/loss of a method against the best of the four isolated
                     algorithms on that task (the per-task oracle), in score points
