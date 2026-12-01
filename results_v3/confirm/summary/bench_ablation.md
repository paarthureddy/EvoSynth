# Ablations: each variant against its own default (12 tasks)

Paired per task on seed means. delta_test_mean: mean change of the selected test score in points (> 0 = the variant is better); W/T/L over tasks, tie within 0.05 points; p: Wilcoxon over tasks, Holm-corrected over the variants of the same method; delta_overtuning: change of mean overtuning (< 0 = less); delta_total_cost_pct: change of the total evaluation cost pooled over tasks (dominated by the expensive tasks); cost_ratio_tasks: per-task geometric-mean ratio of total cost, variant ÷ default (< 1 = cheaper), tasks cheaper / dearer, Wilcoxon p on the log ratios; evals_to_hard: median evaluations to the hard target (runs reaching it) for variant vs default.

| variant | against | delta_test_mean | wtl | p | p_holm | delta_overtuning | delta_total_cost_pct | cost_ratio_tasks | evals_to_hard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evosynth__cost | evosynth | -0.3239 | 2/3/7 | 0.064 | 0.1919 | 0.0234 | -29.2 | 0.841 (8/4, p 0.034) | 262 (34) vs 249 (37) |
| evosynth__tier_random | evosynth | -0.519 | 5/0/7 | 0.2661 | 0.2661 | 0.0052 | -27.1 | 0.837 (9/3, p 0.092) | 338 (30) vs 249 (37) |
| evosynth__cost_tier_random | evosynth | -0.9821 | 3/1/8 | 0.1099 | 0.2197 | 0.0245 | -35.7 | 0.773 (10/2, p 0.042) | 344 (26) vs 249 (37) |
