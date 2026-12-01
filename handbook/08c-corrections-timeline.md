# 08c — Timeline of Corrections

Every correction made to EvoSynth, in order: to the code, to the experimental protocol, to the results and to the claims made from them. The next chapter, [08d](08d-corrections-explained.md), explains each one: what was wrong, how it was found, what changed and what it did to the results. The numbers (C1, C2, …) are the same in both chapters.

The three versions are defined in [01](01-overview.md) § 5. In short: **v1** is the system presented at the panel review on 19 November 2026; **v2** is the corrected system and its first run (25–27 November); **v3** is the set of improvements agreed at the review of 30 November and their results (30 November – 2 December).

---

## 1. The timeline at a glance

```
 6 Aug ─ 18 Nov 2026   v1 developed: dummy objective → breast cancer → synthetic "pathological" data → Covertype
            25 Oct     EvoSynth-Bench v1.0.0 on Zenodo (synthetic data, v1 trajectories)
            19 Nov ●   PANEL REVIEW (v1)
                       │
            25 Nov     C1      restructure, dead code removed (no change in behaviour)
            26 Nov     C2      randomness: one seed per component
                       C3–C11  engine: bandit, the five signals, tier split, checkpoints, injection, sharing
                       C12     CMA-ES updates silently refused
                       C13–C14 PSO seeds and particles; DE selection and targets
                       C15     scale preset 120 left no Tier 2
                       C16–C21 data and evaluation: test overlap, metric, early stopping, failed folds,
                               confirm before select, XGBoost booster
                       C22–C26 experiment harness: shared refit, measured ablation, floors, speed-up, latency
                       C27     docs workflow that never deployed removed
                       C28     EvoSynth-Bench v2.0.0: synthetic data removed, DOI fixed
            27 Nov ●   v2 RUN: Covertype and Adult (EvoSynth-Bench v2.1.0)
                       C29     v1 claims withdrawn and replaced by measured v2 numbers
            28 Nov     C30     framing: "combining optimizers" is not new; islands keep optimizers apart
                       │
            30 Nov ●   REVIEW → v3 work begins
                       C31     v2 results frozen
                       C32     Poker Hand: XGBoost folds failing on unseen classes
                       C33–C36 after the pilot: saturated task, NGOpt parametrization, unstable statistic,
                               targets and plots
             1 Dec     C37     pre-registered confirmation rejects the best ablation (random tier split)
                       C38     Poker Hand: LightGBM unstable with ultra-rare classes
                       C39     wall-clock comparison used unequal parallelism
                       C40     compute claims pooled over tasks; corrected per task and replicated
                       C41–C42 two more over-reaching statements (lowest compute, shared-mode overtuning)
                       C43–C47 documents: factual slips, references, deployment claim, summary default
             2 Dec ●   EvoSynth-Bench v3.0.0 on Zenodo
                       C48     local paths in the published records
                       C49     experiment commands defaulted to the frozen folder
                       C50     stale statements in the handbook and the docs site
```

---

## 2. Before v2: from prototype to panel review

These were changes of direction during development, not corrections of published results, but they explain what v1 was.

| Date | What changed | Why |
|---|---|---|
| 6 Aug | First engine on a dummy objective, then XGBoost on the breast-cancer dataset | Prototype |
| 13–14 Aug | PSO, tier competition and dynamic allocation added; dashboard scaffolded | Core idea |
| 4–7 Sep | Code formatting, Tailwind dashboard, architecture documents | — |
| 25 Oct | A synthetic "pathological" benchmark (30% label noise) and 120 optimizer trajectories published as EvoSynth-Bench v1.0.0; documentation site set up | First public release |
| 16–18 Nov | Covertype benchmark, generic feature engineering, the "UPGS" ablation | Real data before the review |

---

## 3. v1 → v2: 25–27 November

| # | Date | Area | What was wrong (v1) | Correction | Commit |
|---|---|---|---|---|---|
| C1 | 25 Nov | Code | Dead and duplicated code: the pathological and breast-cancer evaluators, the UPGS ablation, a "Hybrid Workflow" document set, an unused `PopulationManager`, scripts at the repository root, constants spread across files | Removed; one package (`src/evosynth`), all settings in `settings/*.toml`, one `evosynth` command, one folder per run. Checked against a seeded reference run: no change in behaviour | `1f04144`…`bcb0f97` |
| C2 | 26 Nov | Reproducibility | Global NumPy random state; CMA-ES reseeded NumPy from the clock; threads made runs non-repeatable | One seed (`run.seed`) and one independent generator per component; a separate data seed | `efd6ae8` |
| C3 | 26 Nov | Engine | `UCB1Bandit` only kept records (c = 1.414); an inline formula made the decisions | The bandit (c = 0.1) makes every promotion and SWAP decision | `f0b7a18` |
| C4 | 26 Nov | Engine | Efficiency was a constant 1.0 | Improvement per second of evaluation time | `f0b7a18` |
| C5 | 26 Nov | Engine | Trend was identical to speed; stagnation tested "zero trend" | Trend = slope over the last 3 scoring calls; stagnation = no improvement since the last call | `f0b7a18` |
| C6 | 26 Nov | Engine | Diversity was the spread of *scores* (0.5 for every 2-member island) | Mean distance between configurations in the latent space; islands of at least 4 | `f0b7a18` |
| C7 | 26 Nov | Engine | The tier split gave Tier 1 the best 40% in rank order, and GA the very best | Stratified split: every island gets the same mix | `f0b7a18` |
| C8 | 26 Nov | Engine | A fixed checkpoint interval k: Tier 2 sometimes never reached a checkpoint | k sized automatically for at least 2 Tier 2 checkpoints | `f0b7a18` |
| C9 | 26 Nov | Engine | Injection overwrote the population list but not the optimizer's internal state | `optimizer.inject` updates particles, distributions and targets | `f0b7a18` |
| C10 | 26 Nov | Engine | Elite sharing pooled both islands' elites and gave both the same set | Pairwise exchange | `f0b7a18` |
| C11 | 26 Nov | Engine | Telemetry gave up if the server was not running at the start; the Step 1 event showed a fixed "N=100"; CMA-ES failures were swallowed | Re-probe every 10 s; real N; failures reported | `f0b7a18` |
| C12 | 26 Nov | CMA-ES | Seeds were reported to `cma` with the first generation, so most updates were refused, silently | Only sampled solutions, one update per generation | `f0b7a18` |
| C13 | 26 Nov | PSO | Re-evaluated its seeds; moved only the first particles when asked for fewer (30 of 40 never moved in the ablation) | Seeds moved on the first step; round-robin particles | `7ab74a1` |
| C14 | 26 Nov | DE | Pooled parents and trials; targets always started at the first members | One-to-one selection; round-robin targets | `7ab74a1` |
| C15 | 26 Nov | Presets | The 120-evaluation scaling budget left no Tier 2 at population 40 | Budgets 300 / 500 / 1000 | `7315f51` |
| C16 | 26 Nov | Data | Test rows could overlap the search subsample | Test rows split off first; exact splits published | `dca6300` |
| C17 | 26 Nov | Data | Accuracy on imbalanced binary data (Adult is 76/24) | ROC AUC for binary datasets, accuracy for multiclass | `dca6300` |
| C18 | 26 Nov | Evaluation | Early stopping on the fold that was then scored | Early stopping on a 15% slice of the training fold | `dca6300` |
| C19 | 26 Nov | Evaluation | A failed fold silently scored 0.5 | Scores 0, printed and counted | `dca6300` |
| C20 | 26 Nov | Selection | The maximum of noisy 2-fold scores was selected directly | Confirm before select: the top 5 re-scored with 5-fold CV | `dca6300` |
| C21 | 26 Nov | Search space | XGBoost's `dart` booster deprecated in XGBoost 3.4 | Booster gene removed: the space is 8-dimensional | `8b819ee` |
| C22 | 26 Nov | Protocol | Optuna and random search were refitted with default settings and 150 trees; EvoSynth with its tuned configuration | One shared confirm-and-refit for every tuned method | `c382f7f` |
| C23 | 26 Nov | Ablation | EvoSynth's diversity and UCB values in the ablation were hard-coded constants | Taken from the controller's own scoring history; isolated runs scored together | `c382f7f` |
| C24 | 26 Nov | Baselines | Untuned "floor" scores (81–81.5%) had no generating script | `evosynth baselines --test defaults` on the same split: 84.7–89.8% | `c382f7f` |
| C25 | 26 Nov | Speed-up | 11.5× claimed from a synthetic 50k × 25 dataset | `evosynth speedup` on Covertype: 6.1× on 12 threads | `c382f7f` |
| C26 | 26 Nov | Inference | "About 2 ms and 150 MB per model", never measured | Measured: 12.5 ms / 470 MB (Covertype), 0.26 ms / 0.4 MB (Adult) | `c382f7f` |
| C27 | 26 Nov | Docs | The repository's docs workflow had failed on every run since October (Pages not enabled) | Removed; the site deploys from its own repository | `f243564` |
| C28 | 26 Nov | Dataset | The synthetic benchmark and v1 trajectories in EvoSynth-Bench; a wrong DOI in its README | v2.0.0: real datasets with exact splits; DOI fixed | (EvoSynth-Bench `42e46d8`) |
| C29 | 27 Nov | Claims | 94.05% on Covertype; a 4.25-point lead over Optuna; random search 93.92% at 120 evaluations | v2 run: EvoSynth 93.89, random search 93.89, Optuna 93.87: a tie | `80821a2`, `17f6c2e` |
| C30 | 28 Nov | Framing | "Combining several optimizers" presented as the novelty; islands keep the optimizers apart | Positioned as a measured portfolio against PAP, AMALGAM and NGOpt; a shared-population mode added in v3 | `68e4023`, `e8bc596` |

---

## 4. v2 → v3: 30 November – 2 December

| # | Date | Area | What was wrong | Correction | Commit |
|---|---|---|---|---|---|
| C31 | 30 Nov | Results | New runs could overwrite the published v2 results | `results/` frozen by a marker file; new runs in `results_v3/` | `f52f741` |
| C32 | 30 Nov | Evaluation | Poker Hand: XGBoost failed folds when the early-stopping slice held a class absent from the training rows (scored 0) | Such rows are dropped from the slice | `2891e1f` |
| C33 | 30 Nov | Benchmark | Task `xgboost_1493` saturated: every method reached the maximum | Tasks screened; replaced by `xgboost_40982` | `a4bc0f9` |
| C34 | 30 Nov | Baselines | NGOpt saw a plain [0,1]<sup>d</sup> array and chose COBYLA on 39 dimensions | Typed parametrization by default; both reported | `a4bc0f9` |
| C35 | 30 Nov | Statistics | "Gap closed to the oracle" unstable when the best single optimizer was nearly the oracle | Reported only when the gap is at least 0.05 points; a hard target added | `a4bc0f9` |
| C36 | 30 Nov | Figures | Anytime curves reused colours for different methods | Distinct styles | `a4bc0f9` |
| C37 | 1 Dec | Ablation | The best ablation (random tier split, +0.35 points) was chosen after looking | Pre-registered test on fresh seeds: −0.52, rejected; default kept | `4fc00e2` |
| C38 | 1 Dec | Evaluation | Poker Hand: LightGBM with `min_child_weight` 0.001 gave 69–99% test for near-identical configurations | `min_child_weight` 0.1; Poker Hand runs redone, old runs kept in `superseded/` | `c834e5e` |
| C39 | 1 Dec | Timing | Real-data times compared EvoSynth with 8 threads against baselines with 1 | Rerun with one thread: no wall-clock win | `ffcc7c9` |
| C40 | 1 Dec | Claims | "2.5–4× less compute to target than DE" and "15–29% less compute" from figures pooled over tasks | Per-task ERT and total compute; replicated on fresh seeds: 0.77× / 0.73× total compute against DE only | `16e9930` |
| C41 | 1 Dec | Claims | "The lowest compute of all methods to the easy target" | False: two Nevergrad variants were lower (but reached it in few runs); removed | `16e9930` |
| C42 | 1 Dec | Claims | "The shared mode has the lowest overtuning" stated as a finding | Not significant against DE (p = 0.34): reported as an observation | `e8bc596` |
| C43 | 1 Dec | Claims | The cost-aware reward credited with a 15% saving over the default reward | Per task 0.99× (seeds 0–4), 0.84× (5–9): the saving comes mostly from the portfolio | `16e9930`, `e8bc596` |
| C44 | 1 Dec | Documents | Poker Hand "10 classes" (9 in the version used); `rbv2_super` "8 learners" (6); the best single optimizer per task; the Nevergrad count; "2,400+" runs (2,268) | Corrected in the paper, report and handbook | `e8bc596`, `99a962d` |
| C45 | 1 Dec | Documents | The report lacked citations for random search, random forest and extra trees; references not all used | Added; references trimmed to those cited (paper 42, report 43) | `46d757f` |
| C46 | 1 Dec | Documents | Handbook chapters claimed a `deploy-docs.yml` workflow that does not exist | The site deploys from the separate `evosynth-docs` repository | `99a962d` |
| C47 | 1 Dec | Code | `evosynth summary` defaulted to the frozen `results/` folder | Defaults to `results_v3/` | `99a962d` |
| C48 | 2 Dec | Release | Run records contained the local repository path, with a user name | Replaced by `.` in EvoSynth-Bench v3.0.0; checked by the export tool | `5dd0a68` |
| C49 | 2 Dec | Code | Every experiment command still defaulted to the frozen `results/`, so `evosynth run` without `--results-dir` stopped with `FrozenResultsError` | Default `results_v3/` | (2 Dec) |
| C50 | 2 Dec | Documents | Stale statements: the Step 1 event (ch 06), the docs deployment and the population size rule (ch 12), runner defaults (commands); on the docs site raw LaTeX and a comparison page describing v1 mechanics and unmeasured latency claims | Corrected; docs site restructured | (2 Dec) |

---

## 5. What each version's results can be compared with

| Results | Produced by | Comparable with |
|---|---|---|
| v1 (`results/archive/2026-11-19_covertype_v1/`) | The panel-review code (tag `v1-panel-review`) | Nothing later: different code, splits and protocol (C2–C26) |
| v2 (`results/`, Zenodo v2.1.0) | The corrected system, seed 42 | v3 real-data runs on Covertype and Adult (`evosynth compare`): EvoSynth selects the same configuration with the same score |
| v3 (`results_v3/`, Zenodo v3.0.0) | v3, with the corrections above | Each other; the Poker Hand runs before C38 are in `superseded/` and are not used |

---

## Quiz

<details><summary>1. Why are the v1 numbers not compared with any later results?</summary>They came from different code (three faulty optimizers, an engine whose signals were partly constants), a different split (test rows could overlap the search sample) and an unequal protocol (the baselines were refitted worse). Any difference would mix all of these.</details>

<details><summary>2. Which v3 claim was rejected by a pre-registered test, and which survived?</summary>The random tier split (+0.35 on seeds 0–2) was rejected on seeds 5–9 (−0.52). The total-compute saving against DE survived: 0.73× on seeds 5–9.</details>

<details><summary>3. What two changes on 1 December concern Poker Hand, and how do they differ?</summary>C32 (30 Nov) fixed XGBoost folds that failed when the early-stopping slice held a class missing from training. C38 fixed LightGBM's instability with ultra-rare classes by raising `min_child_weight` from 0.001 to 0.1.</details>

<details><summary>4. What was wrong with the first v3 compute claim?</summary>It came from medians pooled over all 12 tasks, which a few expensive tasks dominated, and over successful runs only. Per task, compute to a target was not significantly lower; only total compute against DE held, and it was replicated.</details>
