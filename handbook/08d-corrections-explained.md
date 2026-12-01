# 08d — The Corrections Explained

This chapter explains every correction listed in [08c](08c-corrections-timeline.md), using the same numbers. For each one: **what was wrong**, **how it was found**, **what changed**, and **what it did to the results**.

Most corrections were found in one of four ways:

1. **Reading the code against what the documents claimed** (most v1 → v2 corrections, 25–26 November).
2. **Measuring instead of quoting** a number that had never been produced by a script (C23–C26).
3. **A result that looked wrong** and was diagnosed before it was used (C32, C38).
4. **Re-checking a claim before writing it into the paper**, task by task or on fresh seeds (C37, C39–C43).

---

## Part A — v1 → v2 (25–27 November)

### C1 — Restructure without changing behaviour

- **Wrong:** The repository held three generations of experiments side by side: a synthetic "pathological" evaluator, a breast-cancer demo, the "UPGS" ablation and its results, a "Hybrid Workflow" document set with its PDF generator, an unused `PopulationManager`, demo scripts at the root, and constants written into many files.
- **Found:** While planning the fixes: a fix could not be attributed to one change if code was also moving.
- **Changed:** Eight behaviour-neutral steps (R0–R7): dead code removed; one package `src/evosynth`; every constant in `settings/*.toml`, each with what it controls, where it is used and its range; one `evosynth` command; one folder per run with `manifest.json` and `result.json`; v1 results archived unchanged.
- **Effect:** None on results, by design. A seeded end-to-end run gave the same output before and after (only two banner lines differed). Every later change in a result can therefore be traced to a fix, not to a move.

### C2 — Randomness

- **Wrong:** All components drew from NumPy's global random state, so the order in which threads finished changed every later random number. Worse, the `cma` library reseeds NumPy's global generator from the clock when it is given NumPy's default sampler, so any run that used CMA-ES was unrepeatable.
- **Found:** Reviewing how randomness flowed through the code before any re-run: a fix cannot be measured if runs are not repeatable.
- **Changed:** `run.seed` drives all search randomness and `run.data_seed` the data splits. `evosynth/seeding.py` derives an independent generator per component (the engine, each optimizer instance, the tier split, the ablation). CMA-ES samples through its own generator, so `cma` never touches the global state.
- **Effect:** One seed reproduces a run exactly, whatever the thread scheduling. This made every later comparison possible.

### C3 — Who decides: the bandit

- **Wrong:** `UCB1Bandit` existed but only kept records (with c = 1.414); promotions and swaps were decided by a separate inline formula. The documents described the bandit as the decision-maker.
- **Found:** Reading the controller against the documentation.
- **Changed:** The bandit (c = 0.1, `[bandit] c`) is updated at every scoring call and ranks every promotion and both sides of the SWAP rule.
- **Effect:** The documented mechanism is now the implemented one. With c = 0.1 the exploration bonus is 0.04–0.08, which breaks near-ties instead of overriding the composite.

### C4–C6 — The composite signals were partly constants

- **Wrong:** Three of the five signals did not measure what their names said. **Efficiency** was the constant 1.0, so 15% of the composite carried no information. **Trend** was computed exactly like speed, and stagnation was tested as "zero trend", which was the same as zero improvement. **Diversity** was the spread of the islands' *scores*, not of their configurations; for a 2-member island it was always 0.5.
- **Found:** Reading `scoring.py` and checking the printed tables, where efficiency never varied.
- **Changed:** Efficiency = improvement per second of evaluation time (in v3, per unit of reported cost). Trend = least-squares slope of the best score over the last 3 scoring calls. Diversity = mean pairwise distance between the island's latent vectors divided by √d. Islands must have at least 4 members, so presets use a population of 40.
- **Effect:** The composite now distinguishes cheap from expensive progress, sustained from lucky progress, and collapsed from exploring islands. In the v2 Covertype run, PSO's collapsed island (diversity 0.05) ranked third despite a good score.

### C7 — The tier split favoured GA

- **Wrong:** The best 40% of the initial population went to Tier 1 in rank order, sliced contiguously, so GA's island received the very best members and CMA-ES the weakest of that 40%. The tournament was not fair.
- **Found:** Reading `TierManager`.
- **Changed:** A stratified split: the population is cut into rank strata and every island and reserve group gets one random member from each, so all start with the same mix. The old behaviour remains as `tier_split = "elite"`, and `random` was added, both for the ablation.
- **Effect:** A fair Tier 1 competition. In the v3 ablation neither alternative differed significantly from the stratified split.

### C8 — Tier 2 without checkpoints

- **Wrong:** The checkpoint interval k was fixed. With small budgets, Tier 2 ended before its first checkpoint, so no swap, injection or elite sharing could ever happen; the "dynamic" part of the engine was silently off.
- **Found:** Counting Tier 2 iterations for each preset.
- **Changed:** `engine.auto_k` estimates the Tier 2 iterations the budget allows and lowers k so that Tier 2 reaches at least 2 checkpoints; a warning is printed if even k = 1 cannot.
- **Effect:** Every preset now exercises the safeguards. For `evosynth run --full`, k = 3 gives about three checkpoints.

### C9–C10 — Injection and elite sharing bypassed the optimizers

- **Wrong:** Random injection and elite sharing replaced members of an island's population list, but PSO's particles, CMA-ES's distribution and DE's targets were not told, so the optimizer kept searching from its old state and the injected members had little effect. Elite sharing pooled both Tier 2 islands' elites and gave both islands the same set, so the two islands converged towards each other.
- **Found:** Reading the controller and each optimizer's `tell`.
- **Changed:** `optimizer.inject(individuals)`: PSO resets the replaced particles, CMA-ES restarts its distribution around the new population, DE clears its pending targets. Elite sharing is a pairwise exchange: A's worst 20% are replaced by B's best 20% and vice versa.
- **Effect:** Injections and exchanges now change the search, which is their purpose.

### C11 — Telemetry and logging details

- **Wrong:** The engine probed the dashboard server once at start-up and gave up; the Step 1 event always said "N=100"; CMA-ES numerical failures were caught and ignored.
- **Changed:** Re-probe every 10 s, the real population size, failures printed and counted.
- **Effect:** The dashboard can be started after a run, and failures are visible.

### C12 — CMA-ES rarely updated

- **Wrong:** When CMA-ES was seeded with an island, the seed individuals were reported to `cma` together with the first sampled generation. `cma` rejects a `tell` with solutions it did not sample, so the second update of an iteration failed; the exception was swallowed, and the distribution was often never updated. CMA-ES was, in effect, sampling around its starting mean.
- **Found:** While making CMA-ES failures visible (C11): the swallowed exception had been hiding it.
- **Changed:** Seeds only set the starting mean; `tell` buffers results and calls `cma` exactly once per generation with only that generation's samples.
- **Effect:** CMA-ES now adapts. In v1 it had been credited with the Covertype winners at budgets 300 and 500 while barely adapting; those credits are not meaningful.

### C13–C14 — PSO and DE

- **Wrong (PSO):** After seeding, the first `ask` returned the seed positions unchanged, so evaluations were spent re-scoring configurations already scored. When asked for fewer candidates than its swarm size, PSO always moved the first particles; in the ablation, 30 of 40 particles never moved.
- **Wrong (DE):** Trials were pooled with the population and the best kept, which is not DE's one-to-one selection and lets a few good trials crowd out diversity. Targets were indexed from the start on every call, so with small batches only the first members were ever targets.
- **Found:** Reading the optimizers against their textbook definitions; the ablation's logs showed that 30 of 40 PSO particles never moved. Tests now check both behaviours.
- **Changed:** PSO moves its seeds on the first step and visits particles round robin. DE uses one-to-one selection and round-robin targets.
- **Effect:** Both now behave as the textbook algorithms. DE alone became the best single optimizer on the v3 benchmark.

### C15 — A preset without Tier 2

- **Wrong:** The scaling experiment's 120-evaluation budget, at population 40, was used up before Tier 2 began.
- **Changed:** Budgets 300, 500 (default) and 1000.
- **Effect:** Every scaling run now tests the full engine.

### C16 — Test rows could overlap the search data

- **Wrong:** The search sampled its rows from the whole dataset, and the test rows were drawn separately, so they could overlap: some test rows had been seen during the search.
- **Found:** Reading the data pipeline while adding the new datasets.
- **Changed:** `datasets.partition` splits the held-out test rows off first, stratified, then draws the search and train rows from the rest. The exact row indices are published in EvoSynth-Bench.
- **Effect:** Test scores are now honest. v1's 94.05% on Covertype may have benefited from the overlap; v2 scores 93.89 (with a smaller search sample and the shared refit as well, so the parts cannot be separated).

### C17 — The wrong metric for imbalanced data

- **Wrong:** Every dataset was scored by accuracy. On Adult (76% one class), a model predicting the majority class already scores 76%.
- **Changed:** ROC AUC for binary datasets, accuracy for multiclass, used consistently in search, confirmation, refit and baselines.
- **Effect:** Results on binary datasets measure ranking quality, not class balance.

### C18 — Early stopping on the scored fold

- **Wrong:** XGBoost and LightGBM stopped training at the round that was best on the validation fold, and were then scored on that same fold, which makes the score optimistic.
- **Changed:** 15% of the *training* fold is held back for early stopping; the validation fold is used only for the score.
- **Effect:** Search scores are no longer inflated for boosted models relative to forests.

### C19 — Failed folds were invisible

- **Wrong:** A fold whose model raised an error scored 0.5, silently. A configuration that crashed half the time looked mediocre instead of broken.
- **Changed:** A failed fold scores 0; the error is printed and the count is reported in `result.json`.
- **Effect:** Failures are visible. This is how C32 was found.

### C20 — Selecting the luckiest configuration

- **Wrong:** The configuration with the highest 2-fold search score was selected directly. With noisy scores, the maximum favours configurations that were lucky on those folds (overtuning).
- **Changed:** Confirm before select: the 5 best distinct configurations are re-scored with 5-fold CV and the best confirmed one is selected, for EvoSynth and for every baseline.
- **Effect:** In v3, selecting by the raw score instead significantly hurt random search (Holm p = 0.020) and cost EvoSynth 0.09 points on average.

### C21 — A deprecated booster

- **Wrong:** The search space had a `booster` gene with `dart`, which XGBoost 3.4 deprecates (warnings on every fit).
- **Changed:** The gene was removed; XGBoost uses `gbtree`. The space has 8 dimensions.
- **Effect:** None measurable; one fewer dimension.

### C22 — The baselines were refitted worse

- **Wrong:** After the search, EvoSynth's selected configuration was refitted as tuned, but Optuna's and random search's winners were refitted with default hyperparameters and 150 trees. Their test scores did not reflect their searches.
- **Found:** Reviewing the baseline script: Optuna's v1 test score (89.80%) was 4 points below EvoSynth's although its search found a similar configuration.
- **Changed:** One `refit_and_score` for every tuned method: the same confirmation, the same early-stopping rule on the train rows, the same test rows, measured inference cost.
- **Effect:** The largest change of all: v1's "4.25-point lead over Optuna" disappeared. Under the same protocol all three tuners tie on Covertype (C29).

### C23 — The ablation used constants for EvoSynth

- **Wrong:** In the ablation table, the isolated optimizers' diversity, composite and UCB values were measured, but EvoSynth's were typed in as constants.
- **Changed:** EvoSynth's values come from the controller's `scoring_history`; the isolated runs are scored together with the controller's own scoring engine at the same marks; the conclusion text is generated from the numbers.
- **Effect:** The ablation compares like with like.

### C24–C26 — Numbers without a generating script

- **Wrong:** The untuned "floor" scores (81–81.5%), the 11.5× speed-up and "about 2 ms and 150 MB per model" had been quoted in the v1 documents without any script that produced them. The speed-up came from a synthetic 50,000 × 25 dataset.
- **Changed:** `evosynth baselines --test defaults`, `evosynth speedup` and `models/inference.py` measure them on the real splits.
- **Effect:** Floors 84.7–89.8%; speed-up 6.1× on 12 threads (5.85× from threads, 1.17× from early stopping); latency and size depend on the winner: 12.5 ms and 470 MB for the Covertype ExtraTrees, 0.26 ms and 0.4 MB for the Adult XGBoost.

### C27 — A docs workflow that never deployed

- **Wrong:** The main repository's documentation workflow had failed on every run since October (GitHub Pages was not enabled there), while the documents said the site deployed from it.
- **Changed:** The workflow was removed; the public site is built from its own repository, `EVOSYNTH-2027/evosynth-docs`.
- **Effect:** None on results. (The same wrong claim reappeared in two chapters and was corrected again in C46.)

### C28 — The dataset release

- **Wrong:** EvoSynth-Bench v1.0.0 held a synthetic benchmark and trajectories recorded with the v1 engine; its README and metadata pointed to the wrong DOI.
- **Changed:** v2.0.0 replaced them with the real datasets' exact splits, a catalogue and a loader; the DOI was fixed. v2.1.0 (27 November) added the v2 run.
- **Effect:** The published data matches the corrected system.

### C29 — The v1 claims withdrawn

| v1 claim | v2 | Why |
|---|---|---|
| 94.05% test on Covertype | 93.89% | C16 (test overlap), a 10,000-row search sample, C22 |
| Beats Optuna by 4.25 points | Ties Optuna (93.87) | C22: Optuna had been refitted with defaults |
| Random search 93.92% at 120 evaluations | 93.89% at 500, tied | Same protocol for all |
| Untuned floors 81–81.5% | 84.7–89.8% | C24 |
| Speed-up 11.5× | 6.1× | C25 |
| 2 ms / 150 MB per model | 12.5 ms / 470 MB (Covertype) | C26 |

- **Effect:** The v2 conclusion is a tie in accuracy on two datasets, with a shorter search time from parallel evaluation (itself later qualified by C39).

### C30 — The framing

- **Wrong:** On 28 November the faculty raised three objections: combining several strategies is not new; the island and tier machinery was not justified by better results; and islands keep the optimizers apart, so they do not work together on one population.
- **Changed:** The project was repositioned as a measured portfolio: the paper cites population-based algorithm portfolios, AMALGAM and NGOpt as prior art and presents the measurement as the contribution. A shared-population mode (AMALGAM-style) was added in v3, so the optimizers can work on one population.
- **Effect:** On the benchmark the two modes are statistically level; the shared mode has the best mean rank of the EvoSynth variants.

---

## Part B — v2 → v3 (30 November – 2 December)

### C31 — Protecting the published results

- **Wrong:** Nothing stopped a new run from overwriting the v2 results that had just been published on Zenodo.
- **Changed:** `results/FROZEN.md` marks the folder; every command refuses to write there (`FrozenResultsError`). New runs go to `results_v3/`. `evosynth compare` builds before/after tables.
- **Effect:** The v2 results stay exactly as published. (Two command defaults still pointed at the frozen folder: C47, C49.)

### C32 — Poker Hand: classes missing from training

- **Wrong:** Poker Hand's rarest classes have a handful of rows. Sometimes the 15% early-stopping slice of a training fold held a class that the remaining training rows lacked; XGBoost then failed on that fold, which scored 0 (thanks to C19 it was visible).
- **Found:** Poker Hand runs reported failed folds, which C19 had made visible.
- **Changed:** Such rows are dropped from the early-stopping slice (`datasets.splits.drop_unseen_classes`), in the search and in the refit.
- **Effect:** No more failed Poker Hand folds.

### C33–C36 — What the pilot study revealed

A pilot (5 tasks × 3 seeds × 14 methods) ran before the main study to check the design. It found four problems, all fixed before the main study:

- **C33, a saturated task.** On `xgboost_1493` every method reached the maximum score, so the task could not separate methods. `tools/screen_tasks.py` now screens tasks (3.6% of random configurations were within 0.1 points of the best on it); it was replaced by `xgboost_40982`.
- **C34, NGOpt handicapped.** Nevergrad's NGOpt saw a plain [0,1]<sup>d</sup> array, so it could not see which dimensions were categorical and chose COBYLA, a local method, on the 39-dimensional space. A typed parametrization now gives Nevergrad the real variable types. Because typed was not better everywhere, the main study ran both and reports both.
- **C35, an unstable statistic.** "Gap closed to the per-task oracle" divides by the gap between the best single optimizer and the oracle; when that gap is near zero the ratio explodes. It is now reported only when the gap is at least 0.05 points. A harder target (the median method's score) was added next to the easy one.
- **C36, figures.** Anytime curves reused colours, so methods could not be told apart; each now has its own style.

### C37 — An ablation that did not replicate

- **Wrong:** Of 20 one-factor changes, the random tier split looked best (+0.35 points, 9 wins of 12 tasks). It was picked *after* looking at 20 results, so some of its advantage could be chance.
- **Found / changed:** A confirmation run on fresh seeds 5–9, with a decision rule written down before running: adopt it only if a two-sided Wilcoxon test is significant at 0.05 and the change is positive.
- **Effect:** −0.52 points (5 wins, 7 losses, p = 0.27): rejected. The stratified split stays the default, and the paper reports the earlier result as unconfirmed.

### C38 — Poker Hand: LightGBM unstable

- **Wrong:** In the real-data study, Poker Hand test scores ranged from 69% to 99% for near-identical configurations, and EvoSynth's default and cost-aware runs scored 81.2% and 80.6% while Optuna scored 99.4%.
- **Found:** The cross-validation scores were similar for all methods (about 94%), but the refitted models were not: the refit was the problem, not the search.
- **Diagnosis:** The rarest classes have 1 and 14 rows in a training fold. With LightGBM's default `min_child_weight` of 0.001, these few rows produce tiny hessians, and the multiclass leaf values become extreme. The validation loss rose for over 100 rounds, early stopping halted at 12–35 trees, and the result depended on luck. A longer early-stopping patience did not help.
- **Changed:** `evaluation.lgbm_min_child_weight = 0.1` for the search and the refit (untuned default models keep the library default). The Poker Hand runs were redone; the old ones are kept in `results_v3/superseded/`.
- **Effect:** Every LightGBM configuration now scores 99.2–99.3%; all tuners 99.2–99.4%. Adult and HIGGS refits changed by at most 0.01 points, so those runs were kept.

### C39 — Unequal parallelism

- **Wrong:** The real-data study reported EvoSynth's search times as 2–4× shorter than the baselines'. But EvoSynth evaluated 8 candidates in parallel while random search and Optuna evaluated one at a time. Parallel evaluation is an engineering choice any tuner could make, not a property of the search. (The v2 paper had already noted this for v2.)
- **Found:** While writing the results report.
- **Changed:** The cost-aware EvoSynth was rerun on all four datasets with one evaluation thread (`cost_seq`).
- **Effect:** **No wall-clock win**: total search time EvoSynth 7,502 s, Optuna 6,754, NGOpt 7,540, random search 8,494; EvoSynth is 2nd of 4 on three datasets and 3rd on Covertype. A second finding: the one-thread runs chose different models on three datasets, because the cost-aware reward uses measured time. That is now listed as a limitation, with a predicted cost as the fix.

### C40 — The compute claim, pooled over tasks

- **Wrong:** The first v3 report claimed "2.5–4× less compute to target than DE" and "15–29% less compute" for the cost-aware variant. Both came from figures pooled over all 12 tasks: medians of compute-to-target over the runs that reached the target, and means of total compute. Compute differs by orders of magnitude between tasks, so a few expensive tasks dominated, and the median ignored runs that never reached the target.
- **Found:** Re-checking every claim task by task before writing the paper.
- **Changed:** Compute is compared per task: for each task, the ratio EvoSynth ÷ method of total compute and of the **expected running time** (ERT, from the COCO platform: the compute spent by all seeds until the target, counting failures with their whole budget, divided by the number of seeds that reached it); then the geometric mean over tasks, the tasks better/worse, and a Wilcoxon test on the log ratios with Holm correction. Because the remaining claim had also been found after looking, DE and PSO were run on fresh seeds 5–9 (120 runs) under a rule written down first: compute significantly lower **and** the score difference not significant and within ±0.2 points.
- **Effect:** Compute **to a target** is not significantly lower than DE's, PSO's or Optuna's. **Total** compute against DE: 0.77× on seeds 0–4 (11 of 12 tasks, p = 0.002) and 0.73× on seeds 5–9 (10 of 12, p = 0.034), score −0.01 and −0.06 points: confirmed. Against PSO no consistent difference (0.76× then 1.30×). The report, chapter 08b and the overview carry dated correction notes.

### C41 — "The lowest compute to the easy target"

- **Wrong:** The report said EvoSynth had the lowest compute of all methods to reach the easy target.
- **Found:** In the per-task check (C40).
- **Changed:** Removed. Two Nevergrad variants with the array parametrization had lower median compute, although they reached the target in only 22–26 of 60 runs, which is why medians over successful runs mislead.

### C42 — Overtuning in the shared mode

- **Wrong:** The draft claim list stated that the shared mode has the lowest overtuning.
- **Found:** Testing it: against DE, p = 0.34.
- **Changed:** Reported as an observation (lowest mean, 0.051 against 0.087, not significant), not a claim.

### C43 — Where the compute saving comes from

- **Wrong:** The cost-aware reward was credited with saving about 15% over the default reward.
- **Found:** In the per-task check: 0.99× on seeds 0–4 and 0.84× on seeds 5–9, inconsistent. The default EvoSynth also needs 0.78× DE's compute on seeds 0–4.
- **Changed:** The paper says the saving against DE comes mostly from the portfolio itself, and reports the cost-aware variant as the named configuration while the code default stays `composite`.

### C44–C46 — Errors in the documents

- **C44, factual slips.** Poker Hand was described with 10 classes; the OpenML version used has 9. `rbv2_super` has 6 learners, not 8. The count of tasks on which each single optimizer was best was corrected to PSO 6, DE 5, GA 1; the Nevergrad count and the total number of runs (2,268, not "2,400+") were corrected. Found by checking each statement against the data while writing the paper, report and handbook.
- **C45, references.** The report used random search, random forests and extra trees without citing them; both reference lists also held entries cited nowhere. Citations were added and the lists trimmed to cited works (paper 42, report 43).
- **C46, deployment.** Two handbook chapters described a `deploy-docs.yml` workflow that had been removed in C27. Corrected to the separate `evosynth-docs` repository.

### C47 — `evosynth summary` read the frozen folder

- **Wrong:** After C31, `evosynth summary` still defaulted to `results/`, so building the v3 tables needed an explicit `--results-dir`, and forgetting it tried to write into the frozen folder.
- **Changed:** It defaults to `results_v3/`.

### C48 — Local paths in the published records

- **Wrong:** The run records (`manifest.json` commands, runner logs) contained the absolute path of the local repository, which included a user name. The v2.1 release had none, but the v3 records did, about 2,500 times.
- **Found:** Scanning the release folder before publishing.
- **Changed:** `tools/export_bench_release.py` replaces the repository path with `.` in every text file and refuses to finish if any local path remains. The committed manifests in the repository still hold the paths; the published release does not.

### C49 — Every command defaulted to the frozen folder

- **Wrong:** Like `summary` (C47), the run folders of every experiment command (`run`, `scale`, `baselines`, `ablation`, `nas`, `speedup`) still defaulted to `results/`. Since C31, `evosynth run` without `--results-dir` therefore stopped with `FrozenResultsError`. The experiment runner always passed `results_v3/`, so no study was affected, but the quick start in the documentation would have failed.
- **Found:** Checking every command in the new quick-start page against the code.
- **Changed:** `RunContext` defaults to `results_v3/`; help texts and module documentation updated. All 136 tests pass.

### C50 — Stale statements in the handbook and on the docs site

- **Handbook:** chapter 06 said the Step 1 event showed a fixed "N=100" (corrected in C11); chapter 12 still described the removed docs workflow and gave two contradictory minimum population sizes (20 and 40; the rule is 40); the command reference said the runner's v2 plans would write into the frozen folder (the runner defaults to `results_v3/`).
- **Docs site:** formulas were written in LaTeX, which the site does not render, so readers saw raw `$…$`; the comparison page still described v1 mechanics (diversity as score spread, pooled elite migration, three model families) and unmeasured latency claims ("1–3 ms", "50× faster").
- **Changed:** All corrected; the docs site was restructured, with a page that lists these corrections.

---

## What the corrections changed, in one table

| Claim | Before | After |
|---|---|---|
| Accuracy on Covertype | 94.05%, 4.25 points above Optuna (v1) | 93.89%, tied with Optuna and random search (v2) |
| Accuracy on the benchmark | — | Level with DE and PSO; significantly above Optuna, random search, GA and NGOpt (v3) |
| Compute | 2.5–4× less to target than DE (first v3 report) | 0.77× / 0.73× total compute against DE, replicated; nothing significant to a target |
| Time | 2–4× faster than the baselines | No win at equal parallelism |
| Speed-up from parallel evaluation | 11.5× | 6.1× |
| Best ablation | Random tier split, +0.35 | Rejected on fresh seeds |
| Model cost | 2 ms / 150 MB | Depends on the winner: 0.26–12.5 ms, 0.4–470 MB |

Every correction made a claim smaller or removed it. The one that survived a pre-registered test is the total-compute saving against DE.

---

## Quiz

<details><summary>1. Which v1 bug changed the headline comparison with Optuna the most, and why?</summary>C22: Optuna's winner was refitted with default hyperparameters and 150 trees, while EvoSynth's was refitted as tuned. With one shared refit, the 4.25-point lead became a tie.</details>

<details><summary>2. Why is a median over the runs that reached a target misleading?</summary>It ignores the runs that never reached it. A method that reaches the target rarely but quickly gets a small median. ERT counts failed runs with their whole budget and divides by the number of successes.</details>

<details><summary>3. Why did the Poker Hand problem show up in test scores but not in cross-validation scores?</summary>The cross-validation scores were similar for every method (about 94%); the instability came from refitting LightGBM on the train rows, where a few rows of ultra-rare classes drove leaf values to extremes and early stopping cut training at 12–35 trees.</details>

<details><summary>4. What does "pre-registered" mean here, and which two claims went through it?</summary>The decision rule (the test, the threshold, the condition on the score) was written down before the confirmation runs were made. The random tier split (rejected) and the compute saving against DE (confirmed).</details>

<details><summary>5. Why is a wall-clock comparison only fair at equal parallelism?</summary>Evaluating 8 candidates at once is an implementation choice that any tuner could adopt. With one thread each, EvoSynth's total search time was between Optuna's and random search's.</details>
