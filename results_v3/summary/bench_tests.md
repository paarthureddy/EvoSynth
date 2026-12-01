# Tests over 12 tasks and 18 methods

Friedman test on the seed-mean scores: chi² = 114.298, p = 1.865e-16.

Nemenyi critical difference (alpha 0.05): CD = 7.603 average-rank units (q = 3.489); see bench_cd.png.

Portfolio ['ga', 'pso', 'de', 'cmaes']: single best = **de** (mean normalised 0.906); virtual best (best of them per task) = 0.980.

- gap closed by evosynth: **-0.740** (mean normalised 0.851)
- gap closed by evosynth__cost: **-0.278** (mean normalised 0.885)
- gap closed by evosynth__rank: **-0.491** (mean normalised 0.870)
- gap closed by evosynth__shared: **-0.411** (mean normalised 0.876)
- gap closed by ng_cma: **-1.894** (mean normalised 0.765)
- gap closed by ng_cma__array: **-8.447** (mean normalised 0.278)
- gap closed by ng_de: **-1.967** (mean normalised 0.760)
- gap closed by ng_de__array: **-2.588** (mean normalised 0.714)
- gap closed by ng_ngopt: **-6.764** (mean normalised 0.403)
- gap closed by ng_ngopt__array: **-6.579** (mean normalised 0.417)
- gap closed by ng_pso: **-6.866** (mean normalised 0.395)
- gap closed by ng_pso__array: **-6.414** (mean normalised 0.429)

Targets per task (Random Search's mean final test score): ranger_31 75.83, ranger_334 95.49, ranger_41027 86.62, super_14 89.64, super_1475 67.00, super_1501 96.69, super_300 98.17, super_375 97.77, super_40975 98.80, xgboost_1480 75.47, xgboost_40978 95.57, xgboost_40982 83.17

Hard targets per task (median over methods of the mean final test score): ranger_31 76.62, ranger_334 98.36, ranger_41027 87.17, super_14 90.21, super_1475 70.67, super_1501 96.63, super_300 98.16, super_375 97.82, super_40975 98.72, xgboost_1480 76.49, xgboost_40978 97.24, xgboost_40982 87.51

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
