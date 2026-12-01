# Ablations: each variant against its own default (12 tasks)

Paired per task on seed means. delta_test_mean: mean change of the selected test score in points (> 0 = the variant is better); W/T/L over tasks, tie within 0.05 points; p: Wilcoxon over tasks, Holm-corrected over the variants of the same method; delta_overtuning: change of mean overtuning (< 0 = less); delta_total_cost_pct: change of the total evaluation cost pooled over tasks (dominated by the expensive tasks); cost_ratio_tasks: per-task geometric-mean ratio of total cost, variant ÷ default (< 1 = cheaper), tasks cheaper / dearer, Wilcoxon p on the log ratios; evals_to_hard: median evaluations to the hard target (runs reaching it) for variant vs default.

| variant | against | delta_test_mean | wtl | p | p_holm | delta_overtuning | delta_total_cost_pct | cost_ratio_tasks | evals_to_hard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evosynth__w_fitness_down | evosynth | 0.4284 | 7/4/1 | 0.0322 | 0.5938 | -0.0221 | -5.1 | 1.065 (1/10, p 0.042) | 288 (21) vs 246 (18) |
| evosynth__w_efficiency_down | evosynth | 0.3705 | 6/6/0 | 0.0312 | 0.5938 | -0.0055 | 4.4 | 1.042 (1/6, p 0.219) | 254 (20) vs 246 (18) |
| evosynth__w_trend_up | evosynth | 0.358 | 4/7/1 | 0.1562 | 1.0 | -0.0209 | 5.1 | 1.020 (1/6, p 0.297) | 254 (20) vs 246 (18) |
| evosynth__tier_random | evosynth | 0.3524 | 9/0/3 | 0.0342 | 0.5938 | -0.0461 | -37.3 | 0.948 (5/7, p 0.791) | 374 (23) vs 246 (18) |
| evosynth__swap_0.20 | evosynth | 0.2568 | 3/8/1 | 0.625 | 1.0 | -0.0025 | 4.4 | 1.000 (1/5, p 0.438) | 249 (19) vs 246 (18) |
| evosynth__w_speed_down | evosynth | 0.2014 | 5/6/1 | 0.3125 | 1.0 | -0.002 | -9.8 | 1.018 (2/7, p 0.359) | 246 (21) vs 246 (18) |
| evosynth__w_speed_up | evosynth | 0.1525 | 4/6/2 | 0.1562 | 1.0 | -0.0172 | 0.6 | 1.006 (3/4, p 0.812) | 249 (19) vs 246 (18) |
| evosynth__c_1.0 | evosynth | 0.1305 | 6/6/0 | 0.0312 | 0.5938 | 0.0024 | -1.9 | 0.978 (4/2, p 0.156) | 260 (21) vs 246 (18) |
| evosynth__c_0.3 | evosynth | 0.0953 | 5/7/0 | 0.0625 | 0.9375 | -0.0042 | -1.8 | 0.985 (2/3, p 0.812) | 254 (20) vs 246 (18) |
| evosynth__tier_elite | evosynth | 0.0903 | 6/1/5 | 0.8501 | 1.0 | 0.0056 | 1.1 | 1.192 (3/9, p 0.092) | 250 (20) vs 246 (18) |
| evosynth__swap_0.05 | evosynth | 0.0838 | 4/8/0 | 0.125 | 1.0 | -0.0042 | -1.5 | 0.997 (1/3, p 0.875) | 249 (19) vs 246 (18) |
| evosynth__w_diversity_down | evosynth | 0.079 | 2/9/1 | 0.8125 | 1.0 | -0.0221 | 0.4 | 1.013 (2/4, p 0.688) | 244 (19) vs 246 (18) |
| evosynth__w_efficiency_up | evosynth | 0.0769 | 5/6/1 | 0.0625 | 0.9375 | -0.0065 | -6.1 | 0.984 (2/4, p 0.844) | 249 (21) vs 246 (18) |
| evosynth__w_fitness_up | evosynth | 0.0134 | 4/5/3 | 0.625 | 1.0 | -0.0029 | -7.6 | 1.006 (6/4, p 1.000) | 244 (18) vs 246 (18) |
| evosynth__w_trend_down | evosynth | 0.0104 | 2/10/0 | 0.5 | 1.0 | -0.0032 | 0.5 | 1.014 (0/2, p 0.500) | 244 (19) vs 246 (18) |
| evosynth__c_0.03 | evosynth | 0.0 | 0/12/0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.000 (0/0, p 1.000) | 246 (18) vs 246 (18) |
| evosynth__sel_confirm_in_budget | evosynth | -0.0111 | 1/8/3 | 0.625 | 1.0 | -0.0019 | -3.9 | 0.973 (12/0, p 0.000) | 246 (18) vs 246 (18) |
| evosynth__w_diversity_up | evosynth | -0.0114 | 3/6/3 | 0.9453 | 1.0 | -0.0196 | -21.2 | 1.012 (4/4, p 0.945) | 256 (20) vs 246 (18) |
| evosynth__sel_raw | evosynth | -0.0893 | 2/3/7 | 0.064 | 0.9375 | 0.0 | 0.0 | 1.000 (0/0, p 1.000) | 246 (18) vs 246 (18) |
| random__sel_confirm_in_budget | random | -0.0539 | 0/11/1 | 0.5 | 0.5 | 0.0 | -3.6 | 0.962 (12/0, p 0.000) | 283 (4) vs 386 (5) |
| random__sel_raw | random | -0.1101 | 0/4/8 | 0.0098 | 0.0195 | 0.0 | 0.0 | 1.000 (0/0, p 1.000) | 386 (5) vs 386 (5) |
