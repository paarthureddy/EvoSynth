# Tests over 12 tasks and 23 methods

Friedman test on the seed-mean scores: chi² = 99.357, p = 8.352e-12.

Nemenyi critical difference (alpha 0.05): CD = 10.011 average-rank units (q = 3.616); see bench_cd.png.

Targets per task (Random Search's mean final test score): ranger_31 75.95, ranger_334 96.07, ranger_41027 86.94, super_14 89.46, super_1475 67.09, super_1501 96.80, super_300 98.05, super_375 97.60, super_40975 98.79, xgboost_1480 75.46, xgboost_40978 95.37, xgboost_40982 82.91

Hard targets per task (median over methods of the mean final test score): ranger_31 77.12, ranger_334 98.69, ranger_41027 87.15, super_14 90.63, super_1475 70.16, super_1501 96.60, super_300 98.28, super_375 98.21, super_40975 98.84, xgboost_1480 76.79, xgboost_40978 98.15, xgboost_40982 90.32

Definitions
  normalised score   per task: (score − lo) / (hi − lo), lo / hi = the worst / best method's seed mean
  target             per task: Random Search's mean final test score (if it ran; else the median method)
  hard target        per task: the median over all methods of their mean final test score (a level
                     half of the methods do not reach on average)
  evals / cost to target   first evaluation at which the incumbent's test score reaches the target,
                     and the summed evaluation cost (YAHPO: predicted training seconds) up to then;
                     medians over the runs that reach it; runs that never reach it are counted as
                     "not reached" (the reached column). These medians pool all tasks and leave out
                     failed runs, so tasks with expensive models dominate them: descriptive only.
                     Compare methods with the per-task ERT in bench_compute.md
  ERT                expected running time (COCO's aRT), per task and method: (compute, or evaluations,
                     spent by all seeds until the target, counting a run that never reaches it with
                     its whole budget) / (number of seeds that reached it); infinite if none did
  ratio (compute)    per task, EvoSynth variant ÷ other method (< 1 = EvoSynth needs less), aggregated
                     as the geometric mean over the tasks where both are finite; better / worse count
                     all tasks (a finite ERT beats an infinite one); p: Wilcoxon signed-rank on the
                     log ratios, Holm-corrected per EvoSynth variant and measure
  confirm gain       mean over runs of (test score of the configuration the selection strategy picked −
                     test score of the raw best search score): > 0 means confirming helped
  gap closed         (EvoSynth − single best) / (virtual best − single best) on mean normalised scores,
                     portfolio = the isolated ga, pso, de, cmaes runs; 0 = no better than the one best
                     fixed algorithm, 1 = as good as picking the best algorithm per task (an oracle).
                     Reported only when virtual best − single best >= MIN_GAP (0.05): below that the
                     portfolio has too little complementarity and the ratio divides by ~0
  vs best isolated   per task, win/tie/loss of a method against the best of the four isolated
                     algorithms on that task (the per-task oracle), in score points
