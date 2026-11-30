# Tests over 5 tasks and 14 methods

Friedman test on the seed-mean scores: chi² = 33.127, p = 0.001631.

Nemenyi critical difference (alpha 0.05): CD = 8.873 average-rank units (q = 3.354); see bench_cd.png.

Portfolio ['ga', 'pso', 'de', 'cmaes']: single best = **de** (mean normalised 0.984); virtual best (best of them per task) = 0.988.

- gap closed by evosynth: **-11.885** (mean normalised 0.947)
- gap closed by evosynth__cost: **-8.438** (mean normalised 0.958)
- gap closed by evosynth__rank: **-6.305** (mean normalised 0.965)
- gap closed by evosynth__shared: **-23.621** (mean normalised 0.911)
- gap closed by ng_cma: **-228.462** (mean normalised 0.272)
- gap closed by ng_de: **-13.973** (mean normalised 0.941)
- gap closed by ng_ngopt: **-164.974** (mean normalised 0.470)
- gap closed by ng_pso: **-129.508** (mean normalised 0.581)

Targets per task (Random Search's mean final test score): ranger_334 96.07, super_14 89.46, super_375 97.60, super_40975 98.79, xgboost_1493 100.00

Definitions
  normalised score   per task: (score − lo) / (hi − lo), lo / hi = the worst / best method's seed mean
  target             per task: Random Search's mean final test score (if it ran; else the median method)
  evals / cost to target   first evaluation at which the incumbent's test score reaches the target,
                     and the summed evaluation cost (YAHPO: predicted training seconds) up to then;
                     runs that never reach it are counted as "not reached"
  confirm gain       mean over runs of (test score of the configuration the selection strategy picked −
                     test score of the raw best search score): > 0 means confirming helped
  gap closed         (EvoSynth − single best) / (virtual best − single best) on mean normalised scores,
                     portfolio = the isolated ga, pso, de, cmaes runs; 0 = no better than the one best
                     fixed algorithm, 1 = as good as picking the best algorithm per task (an oracle)
