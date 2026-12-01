# Paper notes for the to-do implementation (Phase 1.4; paper 1 claim list: Phase 8.1, at the end)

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

**Outcome (run 2026-12-01, 120 runs):** both primary conditions met. Compute ratio 0.726 (lower on
10/12 tasks, p = 0.034); score −0.057 points (W/T/L 3/1/8, p = 0.110). Secondary: default vs DE 0.86×
(p = 0.27), +0.27 points; cost vs PSO 1.30× (p = 0.11), +0.46 points; default vs PSO 1.54× (p = 0.034).
Tables: `results_v3/confirm/summary/bench_compute.md`, handbook 08b Table A4.

---

# Paper 1: framing and claim list (Phase 8.1, 1 December 2026)

Every number below was checked against the result files on 1 December 2026. The paper may state a
claim only in the wording of its "Say" line; the "Do not say" lines list wordings the evidence does not
support. Sources are relative to `results_v3/`.

## Framing (chosen by the user, 1 December 2026)

EvoSynth is an **online algorithm-selection controller over a portfolio of evolutionary optimizers**
(GA, PSO, DE, CMA-ES) for hyperparameter optimization, with a robust final selection. The case for it:
which single optimizer is best on a task is known only after running them all; EvoSynth matches the
best one on average (DE) with less compute, without knowing in advance which it is.

- **Title (draft):** *EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for
  Hyperparameter Optimization*
- **Main evidence:** 12 YAHPO surrogate tasks × 5 seeds (+ 5 fresh seeds for the replication).
- **Case study:** 4 real datasets, seed 42 (Covertype, Adult, Poker Hand, HIGGS).
- **Dropped from v2:** the "complete AutoML system" positioning and the comparison of full AutoML
  systems as the main result (FLAML beats every tuner on HIGGS; see C7).

## Contributions (as the introduction will list them)

1. A bandit-controlled portfolio of four evolutionary optimizers with two population designs
   (islands with tiers, and a shared AMALGAM-style population), a composite reward with an optional
   cost-aware form, and confirm-before-select final selection.
2. A benchmark protocol for evolutionary HPO portfolios on surrogate tasks with calibrated
   evaluation noise, with per-task compute measures (ERT, total compute) and pre-registered
   confirmation runs.
3. Evidence: accuracy on par with the best single optimizer and significantly above Optuna TPE,
   Random Search, GA and NGOpt; about a quarter less total compute than DE at the same accuracy,
   replicated on fresh seeds; and honest negative results (no time win, no win over PSO, no
   per-task selection better than always using DE).

## Claims

**C1 — Accuracy on par with the best single optimizer.** *(benchmarks, seeds 0–4)*
- Evidence: `summary/bench_table.md`. Mean ranks: DE 3.83, EvoSynth shared 4.83, rank 4.92,
  cost-aware 5.17, PSO 5.25, default 5.75. Friedman p = 1.9 × 10⁻¹⁶; Nemenyi CD = 7.6.
  EvoSynth variants vs DE: Holm p ≥ 0.24; vs PSO: Holm p ≥ 0.76.
- Say: "statistically indistinguishable from the best single optimizer (DE) and from PSO".
- Do not say: "matches DE on every task" (the default loses 9 of 12 tasks to DE, uncorrected
  p = 0.034); "outperforms its members"; "beats the best optimizer per task".

**C2 — Significantly more accurate than standard tuners.** *(benchmarks, seeds 0–4)*
- Evidence: `summary/bench_table.md`, Holm-corrected Wilcoxon over 12 tasks. Cost-aware vs
  Optuna TPE 10/1/1 (p = 0.029), Random Search 10/2/0 (0.021), GA 10/1/1 (0.029), NGOpt typed
  11/1/0 (0.008). Default: Optuna 0.021, GA 0.038, Random 0.017, NGOpt 0.017.
- Say: "significantly better than Optuna TPE, Random Search, GA alone and Nevergrad's NGOpt".
- Note: on surrogate tasks with noise σ = 0.36 points and 500 evaluations. Optuna's TPE is used with
  default settings.

**C3 — About a quarter less total compute than DE at the same accuracy (the main result).**
- Evidence: `summary/bench_compute.md` and `confirm/summary/bench_compute.md` (handbook 08b,
  Table A4). Cost-aware vs DE, per-task geometric-mean ratio of total compute per run:
  0.77 on seeds 0–4 (lower on 11/12 tasks, p = 0.002) and **0.73 on fresh seeds 5–9**
  (10/12, p = 0.034, decision rule fixed beforehand). Score difference −0.01 (p = 0.62) and −0.06
  points (p = 0.11).
- Say: "uses about 25% less training compute than DE at the same accuracy, on two independent seed
  sets; the second was a pre-registered replication".
- Do not say: "2.5–4× less compute"; "reaches targets faster" (C5); "cheaper than every method"
  (it is not cheaper than PSO, Optuna or Random Search in total compute, C4).
- Attribution: the saving comes mainly from the portfolio, not the cost-aware reward. The default
  also uses 0.78× DE's compute on seeds 0–4 (p = 0.007), and the cost-aware reward saves compute
  against the default only on seeds 5–9 (0.84×, p = 0.034; 0.99× on seeds 0–4). Say this in the
  paper. The cost-aware variant is the reported configuration because it is the one whose accuracy
  stayed level with DE on both seed sets.

**C4 — Against PSO, Optuna and Random Search: no total-compute difference.**
- Evidence: Table A4. Cost-aware vs PSO 0.76 (p = 0.18) on seeds 0–4 but 1.30 (p = 0.11) on
  seeds 5–9; vs Optuna 0.92, vs Random 0.95 (n.s.). EvoSynth uses more than GA alone (1.54×) and
  NGOpt (1.31×), which are less accurate (C2).
- Say it plainly in the results and the limitations.

**C5 — Compute to a target: not significantly lower.** *(negative result)*
- Evidence: Table A4, ERT per task. Cost-aware vs DE 0.68 (easy) / 0.87 (hard); vs PSO 0.91 / 0.95;
  vs Optuna 0.62 / 0.49; none significant after Holm. Against Random Search and NGOpt the ratios are
  0.16–0.30 (they rarely reach the targets).
- Say: "no significant difference in compute to reach a target against DE, PSO or Optuna".

**C6 — Wall-clock time: no win.** *(negative result, real data)*
- Evidence: `REPORT.md` limitations; 08b step 13. One evaluation thread per method: totals
  EvoSynth 7,502 s, Optuna 6,754, Random 8,494, NGOpt 7,540; EvoSynth 2nd of 4 on three datasets,
  3rd on Covertype.
- Do not say anything about EvoSynth being faster. Parallel evaluation (6.1× on 12 threads, v2) is
  an engineering property, reported only as such if at all.

**C7 — Real-data case study: the same accuracy as the other tuners.**
- Evidence: `summary/main_table.md`, seed 42. Best EvoSynth variant within 0.12 points of the best
  other tuner on every dataset; best tuner on Adult (93.06 AUC) and HIGGS (79.93 AUC).
  On HIGGS, FLAML (80.87) and untuned LightGBM (80.16) beat every tuner (10,000 search rows).
- Say: "on four real datasets, EvoSynth is within 0.21 points of the best other tuner"; one seed,
  so differences under 0.2 points are ties. (0.21 = the reported cost-aware configuration with one
  thread, `cost_seq`, Poker Hand 99.22 vs Optuna 99.43; the best variant per dataset is within 0.12.)
- Do not say: "EvoSynth is the best AutoML system"; "beats FLAML".

**C8 — Final selection: confirm-before-select matters.**
- Evidence: `ablation/summary/bench_ablation.md`. Random Search with raw selection instead of
  confirm-before-select: 0/4/8, Holm p = 0.020.
- Say: "re-scoring the top candidates before the final pick significantly helps (shown on Random
  Search)". It was not significant for EvoSynth itself.

**C9 — Robust defaults: no single change helps.**
- Evidence: 20 one-factor ablations (`ablation/summary/bench_ablation.md`), none significant after
  Holm, all within ±0.43 points; the most promising (random tier split, +0.35) was rejected on fresh
  seeds (−0.52, p = 0.27; rule fixed beforehand).
- Say: "the method is not sensitive to its weights and constants within the tested ranges".

**Observations, not claims** (report as descriptive, flagged as untested or exploratory):
- Overtuning: the shared population has the lowest mean overtuning (0.050 points vs DE 0.087,
  default 0.102), but it is not significantly lower than DE (p = 0.34), PSO (0.11) or Optuna (1.0);
  only against the default (p = 0.034, not corrected, chosen after looking).
- Anytime curve: the shared population leads from about 150 to 450 evaluations
  (`summary/bench_anytime.png`); descriptive.
- Feature engineering on real data: without the feature-engineering gene, Covertype falls 1.3 points
  and Poker Hand 30 points (seed 42).
- Final model cost: mixed (smaller and faster on Covertype, slower on Poker Hand).
- NAS on Fashion-MNIST: a short demonstration that the engine runs CNN search (N10); no comparison.

## Limitations the paper must state

1. Surrogate benchmarks: scores and costs are YAHPO predictions with added noise; compute is
   predicted training time.
2. Twelve tasks give the tests little power; most compute-to-target differences are not significant.
3. The compute advantage is against DE only, not against PSO alone.
4. EvoSynth does not choose the best optimizer per task better than always using DE (gap closed
   negative).
5. The real case study has one seed.
6. Rewards using measured time make the search path machine-dependent (1 vs 8 threads chose
   different models on 3 of 4 datasets).
7. No wall-clock advantage with equal parallelism.
8. Disclosure: the first version of the results report used pooled compute figures that overstated
   the advantage; the paper uses only per-task figures. (Internal; not needed in the paper itself,
   but the handbook and report keep the correction notes.)

## Paper structure (IEEEtran, `paper/paper.tex`)

| Section | Content | Tables / figures |
|---|---|---|
| Abstract | C1, C2, C3 with numbers; C5–C6 in one clause | |
| 1 Introduction | Problem: no single optimizer is best; portfolios and algorithm selection; contributions | |
| 2 Related work | HPO and CASH; algorithm selection and portfolios (PAP, AMALGAM); population-based and island models; overtuning (Schneider et al. 2025) and selection; benchmarks (YAHPO, rbv2) | |
| 3 Method | Portfolio and islands/tiers; shared population; composite and cost-aware reward; UCB1 promotion, swap, rollback; migration and injection; confirm-before-select | Fig. 1 architecture (update `arch.png` for the shared population) |
| 4 Experimental setup | YAHPO tasks and noise calibration; methods (18); budgets; statistics (Friedman, Nemenyi, Wilcoxon + Holm, ERT); pre-registered confirmation and replication; real case-study protocol | Table I tasks |
| 5 Results | 5.1 Accuracy (C1, C2); 5.2 Compute (C3, C4, C5); 5.3 Ablations and selection (C8, C9); 5.4 Real data (C7, C6) | Table II accuracy; Table III compute per task (both seed sets); Fig. 2 CD diagram; Fig. 3 anytime curves; Table IV ablations (short); Table V real data incl. 1-thread time |
| 6 Discussion | Why the portfolio saves compute against DE (cheaper models explored early?), why it does not beat PSO, when a portfolio helps; threats to validity | |
| 7 Conclusion | | |
| Data availability | Zenodo EvoSynth-Bench new version (8.6) | |

## Open decisions for the user

1. **Reported configuration.** Recommended: the cost-aware variant is "EvoSynth" in the paper, with the
   default as a variant. The settings default (`bandit.reward = "composite"`) stays unchanged unless you
   say otherwise; the paper names the setting.
2. **Venue and page limit.** The current `paper.tex` is IEEEtran conference format. The structure above
   fits about 8 pages; say if the target is shorter (e.g. 6 pages: drop Fig. 3 and Table IV).
3. **NAS demonstration.** Keep as one paragraph (recommended) or drop.
4. **Title.** The draft above, or another wording.
