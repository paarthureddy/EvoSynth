# Ablations: each variant against its own default (12 tasks)

Paired per task on seed means. delta_test_mean: mean change of the selected test score in points (> 0 = the variant is better); W/T/L over tasks, tie within 0.05 points; p: Wilcoxon over tasks, Holm-corrected over the variants of the same method; delta_overtuning: change of mean overtuning (< 0 = less); delta_total_cost_pct: change of mean total evaluation cost; evals_to_hard: median evaluations to the hard target (runs reaching it) for variant vs default.

| variant | against | delta_test_mean | wtl | p | p_holm | delta_overtuning | delta_total_cost_pct | evals_to_hard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evosynth__cost | evosynth | -0.3239 | 2/3/7 | 0.064 | 0.1919 | 0.0234 | -29.2 | 254 (32) vs 249 (37) |
| evosynth__tier_random | evosynth | -0.519 | 5/0/7 | 0.2661 | 0.2661 | 0.0052 | -27.1 | 366 (31) vs 249 (37) |
| evosynth__cost_tier_random | evosynth | -0.9821 | 3/1/8 | 0.1099 | 0.2197 | 0.0245 | -35.7 | 344 (28) vs 249 (37) |
