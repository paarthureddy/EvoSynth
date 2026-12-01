# Paper notes for the to-do implementation (Phase 1.4)

**Written:** 30 November 2026 · **For:** [todo-implementation-plan.md](todo-implementation-plan.md) · Sources were read in full on 29 November 2026 (see [phase0-literature-check.md](phase0-literature-check.md)) unless marked otherwise.

## Definitions the code will use

**Overtuning** (Schneider, Bischl, Feurer, AutoML 2025 Best Paper, arXiv 2506.19540). For a run with incumbents λ₁ … λ_t (the configuration with the best *validation* score after each evaluation) and test loss L:

- overtuning at t: `OT_t = L(λ_t) − min_{t' ≤ t} L(λ_t')` (≥ 0; how much worse the current incumbent is on test than the best earlier incumbent)
- relative overtuning: `OT_t / (L(λ_1) − min_{t' ≤ t} L(λ_t'))`, the share of HPO's test improvement (over the first configuration) that has been lost; 1 = all of it.
- Scores are maximised in EvoSynth, so the code uses loss = 100 − score (% points).
- Reported per run at the end of the budget, plus the share of runs with OT > 0 and with relative OT ≥ 1 ("severe"), as the paper does.

**Where it matters** (same paper): worst with small data, holdout, ROC AUC and flexible models; reduced by repeated CV and larger data. At our 10,000 search rows it is expected to be mild, so on real data the overtuning measurement may show little. The surrogate benchmarks with calibrated noise (Phase 1.3) are where it can be seen.

## Mitigation strategies (Schröder et al., AutoML 2026 Methods, OpenReview pX6n6ca762)

11 fixes on 51 TabArena datasets with HEBO and SMAC. Findings relevant to the `[selection] strategy` choice:

| Fix | Result in the study | Our decision |
|---|---|---|
| Post-hoc ensembling | the only fix that cut overtuning **and** improved test everywhere | not now: conflicts with the single-model output (deferred, as in the repositioning plan) |
| 5×5 repeated CV with early-stopping CV (racing) | helps most on small binary datasets | closest to our `confirm_topk` (re-score the top 5 with 5-fold CV); kept as the default |
| 1SE rule, separate selection set, surrogate-mean selection | did not help | not implemented |
| ML-Plan two-phase, Makarova early stopping ("modify the optimizer") | did not help | not implemented |

**Decision for Phase 4.3:** the three strategies `raw`, `confirm_topk` and `confirm_in_budget` are enough. The plan's "one or two mitigations from the 2026 study" are dropped, because the cheap ones did not help in that study and the one that did (ensembling) is deferred.

## "Search More or Confirm Better?" (Georgiev, Tojtovska, AutoML 2026 late-breaking)

Not publicly available (title only). `confirm_in_budget` implements the trade-off its title names: the confirmation fits are taken from the search budget instead of added on top. It is **not cited** for any finding; at most it is mentioned by title, as concurrent work.

## TabPFN runtime prediction (Ibrahimli, Eggensperger, Adriaensen, AutoML 2026)

Only motivates the cost-aware reward. Stage 1 (Phase 4.2) uses measured seconds on real data and YAHPO's predicted `timetrain` on surrogates, so it needs no TabPFN. The TabPFN stage stays deferred (GPU).

## The Ranking Trick (AutoML 2025)

Basis of the rank-normalised composite (Phase 4.1): rank-based normalisation is robust to outliers and noisy jumps. Not a 2026 paper; no check needed.

## AMALGAM (Vrugt and Robinson, PNAS 2007)

Basis of the shared-population variant (Phase 4.4): one population, several algorithms each create a share of the offspring, and the shares adapt to each algorithm's reproductive success (the number of its offspring that survive). Our variant uses the same survival-share credit, fed to the UCB1 bandit. To cite in the paper as the prior design (with PAP, population-based algorithm portfolios, as the island-style prior art).

## YAHPO Gym (Pfisterer et al., AutoML 2022) and rbv2 data (Binder, Pfisterer, Bischl 2020)

- Each rbv2 evaluation returns one performance estimate per metric (acc, auc, …), predicted by a surrogate trained on 10-fold CV results. There is **no separate test score**. The protocol is therefore: test score = the noise-free surrogate prediction, validation score = prediction + seeded Gaussian noise with σ from Phase 1.3.
- `timetrain` (predicted training seconds) is the cost signal.
- Both rbv2 sources must be cited (YAHPO prints this request).
- yahpo-gym 1.0.2 pins numpy < 2 and ConfigSpace ≤ 0.6.1. It runs with numpy 2.4 and ConfigSpace 1.2 after one compatibility shim (`ConfigurationSpace._sort_hyperparameters` as a no-op; the order it sets is never used). Installed without dependencies in `.venv/`.

## Confirmation run (fixed 2026-11-30, before running)

The ablation (results_v3/ablation, seeds 0-2) picked out one setting after looking at the results:
`engine.tier_split = "random"` beat the default (stratified) on 9/0/3 tasks, +0.35 points, −37 % compute,
not significant after Holm (p 0.59). Because it was chosen after looking, it is tested again on fresh seeds.

- Plan `v3-confirm`: all 12 tasks, seeds 5-9 (never run before), EvoSynth default, tier_random, cost
  (the new default chosen by the user), cost + tier_random. Folder results_v3/confirm.
- Primary test (one test, no correction): tier_random vs default, two-sided Wilcoxon signed-rank over
  the 12 tasks on seed means of the selected test score, alpha 0.05.
- Secondary (reported, not decisive): cost + tier_random vs cost, same test; change of total cost and
  overtuning.
- Decision rule: the random tier split becomes the default only if the primary test is significant AND
  the mean change is positive. Otherwise the paper reports it as an exploratory, unconfirmed finding and
  the default stays stratified.

## Compute replication on fresh seeds (fixed 2026-12-01, before running)

The Phase 8 claim check (per-task statistics instead of medians pooled over tasks) left one compute claim
standing on seeds 0-4: cost-aware EvoSynth (`evosynth__cost`) uses less total compute than DE alone
(per-task geometric-mean ratio 0.77, lower on 11/12 tasks, Wilcoxon p = 0.001) at the same test score
(7/5 tasks, p = 0.62). It was found after looking at the data, so it is re-tested on seeds 5-9, where
`evosynth` and `evosynth__cost` already ran (v3-confirm) and DE and PSO alone are now run
(plan v3-confirm-iso, results_v3/confirm).

- Unit: per task, the seed mean over seeds 5-9. Tests: two-sided Wilcoxon signed-rank over the 12 tasks.
- **Primary (compute):** log of total compute per run, `evosynth__cost` vs `de`. Confirmed if p < 0.05
  and the geometric-mean ratio is < 1.
- **Primary (accuracy):** selected test score, `evosynth__cost` vs `de`. "Same accuracy" is claimed only
  if this test is not significant AND the mean difference is within ±0.2 points (the real-data tie
  margin). If EvoSynth is significantly worse, the claim becomes a compute-accuracy trade-off and the
  paper says so with the numbers.
- The two primary tests are reported without correction; the claim needs both.
- Secondary (reported, not decisive): the same two tests for `evosynth` (default) vs `de`, and for both
  variants vs `pso`; ERT to the easy and hard targets (targets on seeds 5-9 have no Random Search run,
  so they are the median method's score); Holm over the secondary tests.
- Whatever the outcome, the paper reports the seeds 0-4 and 5-9 results side by side.
