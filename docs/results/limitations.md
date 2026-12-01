# Limitations

What the evidence does not show, and what could weaken what it does.

## What EvoSynth does not achieve

* **Not more accurate than the best single optimizer.** It ties DE and PSO alone; on 11 of 12 tasks it scores below the best of the four optimizers run alone.
* **No per-task selection.** It does not pick the best optimizer for a task better than always running DE. The bandit allocates budget usefully, but not well enough to beat the oracle choice.
* **No compute advantage over PSO.** The saving holds against DE on two seed sets; against PSO it reversed between seed sets.
* **No compute advantage to a target score.** Total compute is lower than DE's; compute to reach a given score is not significantly lower.
* **No wall-clock win at equal parallelism.** EvoSynth's earlier speed came from evaluating in parallel, which any tuner could do.

## Threats to validity

* **Surrogates, not training.** Benchmark scores and costs are YAHPO Gym predictions from real training runs, with calibrated noise added. They are realistic but not real; the real-data study covers only four datasets.
* **Twelve tasks.** Statistical tests over 12 tasks have limited power: real but small differences can go undetected, and many comparisons need correction.
* **One seed on real data.** Differences under about 0.2 points between tuners are within run-to-run variation.
* **Machine-dependent cost.** On real data the cost-aware reward uses measured seconds, so the same seed can choose different models on different machines or thread counts (it did on three of four datasets). A predicted training cost would make runs reproducible across machines.
* **Inactive dimensions.** For forests, three of the eight latent dimensions have no effect; they drift neutrally and dilute the diversity signal.
* **Four families hard-coded in island mode.** The tier split assumes exactly four optimizers; adding a fifth needs that logic generalised.
* **Search-time shortcuts.** Forests are capped at 150 trees and the search uses 10,000 rows with 2-fold CV. This keeps evaluations cheap but makes many good configurations look the same on Covertype.

## Results that were corrected

Several claims had to be withdrawn or corrected along the way: the panel-review numbers, a pooled compute claim, and timing comparisons with unequal parallelism, among others. All are listed with dates in [Corrections and History](/results/history).
