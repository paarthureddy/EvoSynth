# Ablations and Replication

## Ablations

Each ablation changes one setting of EvoSynth (default island mode) and compares it with the default on the same 12 tasks and seeds 0–2, paired per task.

| Change | Variants |
|---|---|
| Composite weights | Each of the five weights × 1.5 and × 0.5, the other four rescaled so the weights sum to 1 (10 variants) |
| UCB1 exploration constant c | 0.03, 0.3, 1.0 (default 0.1) |
| SWAP margin | 0.05, 0.20 (default 0.10) |
| Tier split | `random`, `elite` (default `stratified`) |
| Final selection | `raw`, `confirm_in_budget` (default `confirm_topk`), for EvoSynth and for random search |

### Results

Mean change of the selected test score (points; above 0 = the variant is better), win/tie/loss over the 12 tasks, and the Holm-corrected Wilcoxon p:

| Variant | Change | W/T/L | Holm p |
|---|---|---|---|
| Fitness weight × 0.5 | +0.43 | 7/4/1 | 0.59 |
| Efficiency weight × 0.5 | +0.37 | 6/6/0 | 0.59 |
| Trend weight × 1.5 | +0.36 | 4/7/1 | 1.00 |
| **Random tier split** | +0.35 | 9/0/3 | 0.59 |
| SWAP margin 0.20 | +0.26 | 3/8/1 | 1.00 |
| c = 1.0 | +0.13 | 6/6/0 | 0.59 |
| Elite tier split | +0.09 | 6/1/5 | 1.00 |
| … 12 more EvoSynth variants | −0.01 to +0.20 | | ≥ 0.94 |
| Selection `raw` (EvoSynth) | −0.09 | 2/3/7 | 0.94 |
| Selection `raw` (random search) | −0.11 | 0/4/8 | **0.020** |
| Selection `confirm_in_budget` (random search) | −0.05 | 0/11/1 | 0.50 |

* **None of the 20 EvoSynth changes is significant**; all lie within ±0.43 points. The defaults stay.
* **Confirm-before-select earns its place:** selecting by the raw search score significantly hurts random search.

## The confirmation run

The random tier split looked promising (+0.35 points, 9 wins of 12 tasks) but was chosen *after* looking at the results, so it was re-tested on fresh seeds 5–9 under a rule fixed beforehand:

> The random tier split becomes the default only if a two-sided Wilcoxon test over the 12 tasks against the default is significant at 0.05 **and** the mean change is positive.

**Result: rejected.** On the fresh seeds the random split was −0.52 points (5 wins, 0 ties, 7 losses, p = 0.27). The stratified split stays the default, and the earlier result is reported as an unconfirmed exploratory finding.

## The compute replication {#the-compute-replication}

The claim that cost-aware EvoSynth needs less total compute than DE at the same accuracy was also found after looking at seeds 0–4, so DE and PSO alone were run on seeds 5–9 (120 runs) under a rule written down first:

> **Compute:** the per-task log ratio of total compute, cost-aware EvoSynth against DE, two-sided Wilcoxon over the 12 tasks; confirmed if p < 0.05 and the geometric-mean ratio is below 1.
> **Accuracy:** "same accuracy" is claimed only if the score test is not significant **and** the mean difference is within ±0.2 points (the real-data tie margin). If EvoSynth were significantly worse, the claim would become a compute–accuracy trade-off.
> Both primary tests are needed; the seeds 0–4 and 5–9 results are reported side by side whatever the outcome.

**Result: confirmed.** Compute ratio 0.73 (lower on 10 of 12 tasks, p = 0.034); score −0.06 points (3 wins, 1 tie, 8 losses, p = 0.11).

Secondary results, reported but not decisive: the default EvoSynth against DE 0.86× (p = 0.27, +0.27 points); cost-aware against PSO 1.30× (p = 0.11, +0.46 points); default against PSO 1.54× (p = 0.034).

The full rules, as written before the runs, are in `DECISION_RULES.md` in the [EvoSynth-Bench release](https://doi.org/10.5281/zenodo.24728489).

## What this means

The engine's constants are not finely tuned to the benchmark: no single change matters significantly. The one claim that survived a pre-registered test on fresh seeds is the compute saving against DE; the one that looked best in the ablation did not survive.
