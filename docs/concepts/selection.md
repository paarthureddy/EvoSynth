# Selection and Final Model

A search ends with hundreds of evaluated configurations, each scored with a cheap, noisy estimate: 2-fold cross-validation on a sample of the data. Picking the one with the highest of those scores favours configurations that were *lucky* on those folds. This is **overtuning**: the selected configuration's true score falls below that of a better configuration the search had already evaluated.

EvoSynth separates searching from selecting, and selecting from testing.

## The three sets of rows

Every dataset is split once, with a fixed data seed, before any search starts:

| Rows | Size (most datasets) | Used for |
|---|---|---|
| **Test** | 20,000 (Adult 12,000) | Split off first. Never seen by any search or selection; the final model is scored on them once |
| **Search** | 20,000 (10,000 in the reported real-data runs) | Every method's cross-validation during the search and the confirmation |
| **Train** | 60,000 (Adult 36,000) | Refitting the selected configuration |

The exact row indices are published in [EvoSynth-Bench](https://doi.org/10.5281/zenodo.23645119).

## Confirm before select

After the search, the five best **distinct** configurations are re-scored with 5-fold cross-validation on the search rows, and the best confirmed one is selected. Five folds give a less noisy estimate than two, so a lucky configuration is less likely to win.

`[selection] strategy` chooses how:

| Strategy | What it does | Budget |
|---|---|---|
| `raw` | Select the configuration with the best search score | — |
| `confirm_topk` (default) | Re-score the top 5 with 5-fold CV; select the best confirmed one | The confirmation fits are not counted in the search budget |
| `confirm_in_budget` | The same confirmation | Paid from the budget: the search gets 500 − ⌈5 · 5 / 2⌉ = 487 evaluations |

With `refit_raw_best = true` (the default), the configuration with the best raw search score is refitted too, and its held-out score is stored next to the selected one, so every run shows whether confirming helped.

**Every method gets the same selection.** Random search, Optuna, Nevergrad and each optimizer alone go through exactly the same step, so differences between methods come from their search, not from how the final configuration was picked.

### Does it help?

On the 12-task benchmark, selecting by the raw score instead of confirming significantly hurt random search (Holm p = 0.020: 0 wins, 4 ties, 8 losses). For EvoSynth it lost 0.09 points on average (2 wins, 3 ties, 7 losses), not significant. Paying for confirmation from the budget made no difference. So confirmation earns its place, mostly for methods that sample broadly.

## Refit and test

The selected configuration is trained once on the train rows (boosted models early-stop on 15% of them), scored once on the test rows, and saved as `model.pkl`. Its prediction latency (one row, one thread) and its size are measured. EvoSynth delivers **one model**: serving it costs what that model costs, unlike an ensemble.

## Overtuning, measured

On the surrogate benchmark the true (noise-free) score of every configuration is known, so overtuning can be measured exactly: the true score of the best configuration evaluated minus the true score of the one selected. Mean overtuning per run, in points:

| Method | Overtuning |
|---|---|
| EvoSynth, shared population | 0.051 |
| Optuna TPE | 0.056 |
| CMA-ES alone | 0.066 |
| PSO alone | 0.069 |
| DE alone | 0.087 |
| EvoSynth, cost-aware | 0.087 |
| Random search | 0.093 |
| EvoSynth, default | 0.102 |

The differences are small and not significant, but they show how much a noisy search can be misled: about a tenth of a point on average.
