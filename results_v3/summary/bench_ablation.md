# Ablations: each variant against its own default (12 tasks)

Paired per task on seed means. delta_test_mean: mean change of the selected test score in points (> 0 = the variant is better); W/T/L over tasks, tie within 0.05 points; p: Wilcoxon over tasks, Holm-corrected over the variants of the same method; delta_overtuning: change of mean overtuning (< 0 = less); delta_total_cost_pct: change of the total evaluation cost pooled over tasks (dominated by the expensive tasks); cost_ratio_tasks: per-task geometric-mean ratio of total cost, variant ÷ default (< 1 = cheaper), tasks cheaper / dearer, Wilcoxon p on the log ratios; evals_to_hard: median evaluations to the hard target (runs reaching it) for variant vs default.

| variant | against | delta_test_mean | wtl | p | p_holm | delta_overtuning | delta_total_cost_pct | cost_ratio_tasks | evals_to_hard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evosynth__cost | evosynth | 0.37 | 7/2/3 | 0.2036 | 0.4072 | -0.0153 | -15.4 | 0.991 (6/6, p 0.850) | 243 (46) vs 258 (48) |
| evosynth__shared | evosynth | 0.2774 | 6/2/4 | 0.3804 | 0.4072 | -0.0518 | -1.1 | 1.030 (9/3, p 0.622) | 164 (44) vs 258 (48) |
| evosynth__rank | evosynth | 0.0721 | 6/4/2 | 0.0923 | 0.2769 | 0.0234 | -3.6 | 0.958 (7/5, p 0.339) | 258 (46) vs 258 (48) |
| ng_cma__array | ng_cma | -2.1618 | 1/0/11 | 0.0093 | 0.0093 | -0.0278 | -84.0 | 0.358 (11/1, p 0.001) | 158 (8) vs 155 (36) |
| ng_de__array | ng_de | -0.127 | 4/1/7 | 0.3013 | 0.3013 | 0.0148 | -23.7 | 0.830 (9/3, p 0.176) | 281 (31) vs 272 (37) |
| ng_ngopt__array | ng_ngopt | -0.6233 | 5/1/6 | 0.791 | 0.791 | -0.0464 | -30.5 | 0.590 (9/3, p 0.077) | 162 (14) vs 280 (8) |
| ng_pso__array | ng_pso | 0.3578 | 8/1/3 | 0.2334 | 0.2334 | -0.0237 | -21.4 | 1.123 (4/8, p 0.677) | 161 (16) vs 118 (8) |
