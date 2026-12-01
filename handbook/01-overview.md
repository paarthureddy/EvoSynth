# 01 — Overview

**EvoSynth: Dynamic Multi-Armed Bandit Meta-Optimizer for Automated Model Selection and Hyperparameter Tuning**

**Project:** Group G002, Capstone / Project Phase 2 (course 23CSE498), Department of CSE.
**Team:** Shivam Kharat, Siddharth Ladda, Kaushal Loya, Paarthu Reddy, Priyansh Narang. **Guide:** Dr. Thangavelu S.
**Links:** GitHub `https://github.com/paarthureddy/EvoSynth` · Documentation `https://evosynth-2027.github.io/evosynth-docs/` · Dataset (Zenodo) `https://doi.org/10.5281/zenodo.23645119`

This chapter is the place to start. It states the problem, explains the idea behind EvoSynth and how a run works, summarises what the experiments found, and shows how the rest of the handbook is organised. Readers new to machine learning or evolutionary algorithms can read the three short background chapters (00a–00c) after this one.

---

## 1. Problem statement

### 1.1 In plain words

A machine-learning model has two kinds of settings:

- **Parameters** are learned from the data during training, such as the split points of a decision tree.
- **Hyperparameters** must be chosen before training, such as which model family to use, how many trees, how deep they grow, and how fast a boosted model learns.

The right hyperparameters can change accuracy by several points, and they differ from dataset to dataset. Finding them is a search problem:
- every candidate setting has to be trained and validated before its quality is known;
- each such **evaluation** costs real compute;
- so a tuner gets a fixed budget of evaluations and must spend it well.

Automated machine learning (**AutoML**) tools run this search for the user. Almost all of them use **one search algorithm** for the whole run.

### 1.2 Why current approaches fall short

| Approach | Weakness |
|---|---|
| **Grid search and random search** | Grid search grows exponentially with the number of hyperparameters. Random search ignores everything it has already learned. |
| **One "smart" optimizer** (Bayesian optimisation such as TPE, or one evolutionary algorithm such as a GA or PSO) | Each algorithm suits some search landscapes and fails on others. Fast-converging methods (PSO, CMA-ES) get trapped on noisy or multi-peaked landscapes; broadly exploring methods (GA, DE) converge slowly near the optimum. Once a tool has committed to its algorithm, it cannot change strategy when the algorithm stalls, so the rest of the budget is wasted. |
| **Heavy ensembling** (H2O, AutoGluon stacking) | Accuracy improves, but every prediction passes through 10–50 models, which multiplies prediction latency, memory and maintenance cost. |

The **No Free Lunch theorem** (Wolpert & Macready, 1997) explains why no single optimizer can be the answer: averaged over all problems, no optimizer beats any other. Committing to one algorithm is a bet that the user's problem suits it.

### 1.3 The problem statement

> AutoML systems rely on a single, fixed optimizer that can stagnate on non-convex, noisy hyperparameter landscapes and waste the search budget. Because no single optimizer dominates on every problem, a tuner should be able to **switch search strategies adaptively during the search**, while still delivering **one deployable model** rather than an ensemble.

### 1.4 Research gap

At the start of the project we found no framework that:
- runs several optimizers on the same problem at the same time;
- detects live which of them is making progress and which has stalled;
- moves the budget between them during the run;
- and still returns a single model.

EvoSynth was built to fill that gap.

---

## 2. Objectives

1. Build a meta-optimizer that uses a **UCB1 multi-armed bandit** to route the evaluation budget to the optimizer that is performing best, while the search runs.
2. **Switch strategies live** (tier swaps), based on stagnation and diversity monitoring.
3. Deliver a **single deployable model** instead of an ensemble, and measure its prediction cost.
4. Make the search **observable live** (a "glass box") through a dashboard.
5. Stay **dataset-agnostic**: the same engine handles tabular model selection and neural architecture search.

---

## 3. Our approach: EvoSynth in one page

EvoSynth is an AutoML / hyperparameter-optimisation framework written in Python. Instead of one search algorithm, it runs a **portfolio of four population-based optimizers** on the same problem:

- Genetic Algorithm (**GA**)
- Particle Swarm Optimization (**PSO**)
- Differential Evolution (**DE**)
- **CMA-ES**

A **controller** watches all four and gives more of the shared evaluation budget to whichever is currently making progress.

How one run works:

1. **One common search space.** Every hyperparameter, including categorical choices such as the model family (`XGBoost`, `LightGBM`, `RandomForest`, `ExtraTrees`) and the feature-engineering strategy, becomes one coordinate in the unit hypercube `[0,1]^d`. All four optimizers can then search the same mixed space.
2. **Initial population.** A random population of configurations is evaluated in parallel, by cross-validation on the dataset's search rows.
3. **Two tiers.** 40% of the population is split into four equal **Tier 1** islands, one per optimizer, each with the same mix of good and weak members. The other 60% is held in reserve.
4. **Tier 1 tournament.** The four optimizers evolve their islands for a few iterations.
5. **Scoring and promotion.** A **composite score** rates each optimizer on fitness, speed, efficiency, diversity and trend. A **UCB1 bandit** adds an exploration bonus, and the top two optimizers are promoted to **Tier 2**, where each receives half of the reserve.
6. **Main loop.** Tier 2 and the remaining Tier 1 optimizers keep running. At regular checkpoints the controller can:
   - **swap** a surging Tier 1 optimizer with the weakest Tier 2 optimizer (and undo the swap if it does not pay off);
   - **inject** fresh random configurations into islands that have stalled;
   - **share elites** between the Tier 2 islands.
7. **Output.** The five best configurations are re-checked with a more careful 5-fold cross-validation (*confirm before select*). The winner, **one model** with its hyperparameters and feature engineering, is retrained on the training rows and scored once on held-out test rows that no search ever saw, and its prediction time and size are measured.

Every step is streamed live to a web dashboard, so the search can be watched as it happens.

### 3.1 Why a portfolio (the No Free Lunch answer)

| Optimizer | Strength | Weakness |
|---|---|---|
| GA | Global exploration through crossover and mutation | Slow convergence near the optimum |
| PSO | Fast movement driven by personal and global bests | Premature convergence on multi-peaked or noisy landscapes |
| DE | Robust navigation by vector differences | Sensitive to loss of diversity |
| CMA-ES | Learns correlations between parameters, so it fine-tunes smooth regions well | Heavier computation, and largely local |

EvoSynth does not try to design one perfect algorithm. It measures each optimizer's progress online and moves the budget to whichever is working on the problem at hand.

### 3.2 Why this is not ensembling

| | Ensembling (stacking, blending, voting) | EvoSynth |
|---|---|---|
| Where it operates | Prediction: combines the outputs of M trained models every time a prediction is made | Search: coordinates M *search algorithms* during offline tuning |
| What is delivered | M models deployed together | **One** model |
| Prediction cost | Grows with M (latency and memory) | One model |
| Why diversity helps | Averaging reduces variance | Different search strategies escape local optima |

The several algorithms exist **only during the search**. Production receives one model.

---

## 4. The workflow and the architecture

The controller prints a "STEP n" header for each stage.

| Stage | Name | What happens |
|---|---|---|
| 0 | Problem definition and latent mapping | The search space (discrete, categorical and continuous) is mapped to `[0,1]^d`. |
| 1 | Parallel population initialisation | `pop_size` (N) random vectors are evaluated in parallel batches. |
| 2 | Two-tier split | A **stratified** split: 40% of N go to four equal Tier 1 islands and 60% to two reserve groups. Each receives one member from every fitness-rank stratum, so every island starts with the same mix of good and weak members. |
| 3 | Tier 1 tournament | GA, PSO, DE and CMA-ES evolve their islands for `t1_iters` iterations. Islands without improvement at a check get 50% random injection. |
| 4 | Meta-control and promotion | The composite score (fitness, speed, efficiency, diversity, trend) and the UCB1 bandit rank the optimizers; the top two are promoted and each takes one reserve group. |
| 5 | Tier 2 exploitation and safeguards | Tier 2 and the remaining Tier 1 run until the budget is spent. Every `k` iterations a checkpoint handles swaps (with a grace period and rollback), stagnation injection and top-20% elite sharing. |
| 6 | Selection, output and observability | The top 5 distinct configurations are re-scored with 5-fold CV; the selected one is retrained on the training rows and scored once on the held-out test rows, with prediction time and size measured. Telemetry streams to the dashboard throughout. |

```mermaid
flowchart TD
    subgraph Step0["Step 0: Problem Definition"]
        A[Search Space: Discrete, Categorical & Continuous] --> B["Universal Latent Space [0,1]^d"]
    end
    subgraph Step1["Step 1: Population Initialization"]
        B --> C[Evaluate Initial Population in Parallel across CPU threads]
    end
    subgraph Step2["Step 2: Tiered Split"]
        C --> D1[Tier 1: 40% → 4 stratified islands]
        C --> D2[Tier 2 reserve: 60% → 2 stratified groups]
    end
    subgraph Step3["Step 3: Tier 1 Tournament"]
        D1 --> E1[GA] & E2[PSO] & E3[DE] & E4[CMA-ES]
        E1 & E2 & E3 & E4 --> F[Parallel evaluation with early stopping]
    end
    subgraph Step4["Step 4: Meta-Control & Promotion"]
        F --> G[Composite Score: fitness, speed, efficiency, diversity, trend]
        G --> H[+ UCB1 exploration bonus]
        H --> I[Promote Top-2 to Tier 2]
    end
    subgraph Step5["Step 5: Tier 2 Exploitation & Safeguards"]
        I --> J1[Two T2 islands + two T1 islands]
        D2 -. reserve seeds .-> J1
        J1 --> S{Checkpoint every k iters}
        S --> SW[SWAP if best T1 > worst T2 + 0.10 → grace 5 iters / rollback]
        S --> ST[No improvement → inject random vectors]
        S --> EL[Pairwise elite sharing: top 20% between the T2 islands]
    end
    subgraph Step6["Step 6: Output & Observability"]
        J1 --> O[Confirm before select: top 5 re-scored with 5-fold CV]
        O --> R[Refit on train rows → one score on held-out test rows]
        G & H & J1 -. SSE telemetry .-> Q[React Glass-Box Dashboard]
    end
```

### 4.1 The architecture figure

![EvoSynth architecture](../paper/figures/arch_v3.png)

The figure (`paper/figures/arch_v3.png`; vector version `arch.pdf` in the paper, report and slides; editable source `arch.drawio`) is also on the documentation site and the GitHub page. It reads left to right in four panels, with the evaluation archive underneath.

1. **Search space and evaluation (blue).**
   - **Latent encoding:** every configuration is a vector z in [0,1]^d; numbers are decoded linearly or on a log scale, choices by bins, and hyperparameters the decoded model does not use are carried along inactive.
   - **Evaluator:** returns a score s and a cost c. On real data: 2-fold cross-validation on the search rows, c = measured seconds. On the surrogate benchmarks: the YAHPO prediction plus Gaussian noise, c = predicted training time.
   - **Initial population:** N random vectors, evaluated and split by a stratified draw, so no optimizer starts with better members.
2. **Portfolio controller (green), one of two modes per run.**
   - **(a) Island mode:** Tier 1 holds 40% of N as four islands of N/10, one each for GA, PSO, DE and CMA-ES; 60% waits in reserve as two groups. The top two are promoted to Tier 2, each taking a reserve group, and the two Tier 2 islands exchange their best 20%.
   - **(b) Shared-population mode (AMALGAM-style):** one population P; each generation the optimizers create N offspring from P in shares set by the bandit (at least 0.1 N each); the best N of parents and offspring survive; an optimizer's credit is the share of its offspring that survived.
3. **Credit assignment and bandit (orange).**
   - **Composite reward:** C = 0.30 fitness + 0.25 speed + 0.15 efficiency + 0.15 diversity + 0.15 trend, min-max normalised over the optimizers (shared mode: the survival credit).
   - **Cost-aware reward (optional):** R = C / clip(relative cost per evaluation, 0.25, 4), so cheaper optimizers rank higher at equal reward.
   - **UCB1 bandit:** U = R + c·√(ln N_total / n_i), c = 0.1.
   - **Allocation decisions:** islands: promote the top 2, swap when a Tier 1 optimizer leads by more than 0.10, roll back after 5 iterations without a new best, inject random vectors into stagnant islands; shared mode: offspring shares follow U.
4. **Selection and output (purple).** Confirm before select (top 5 re-scored with 5-fold CV), select the best confirmed configuration, refit once on the train rows, score once on the held-out test rows with prediction time and model size measured, and deliver a single model.

**Evaluation archive:** every evaluated (z, s, c) in order, with the run seed; the final selection and all trajectories come from it. Solid arrows are data flow, dashed arrows are control decisions and seeding.

### 4.2 The title, word by word

| Title component | What it means in the system | Implemented in |
|---|---|---|
| **Dynamic** | The allocation of budget among optimizers changes during the run through promotion, swaps, rollback and injection. | `src/evosynth/engine/controller.py` |
| **Multi-Armed Bandit** | Each optimizer is an "arm". Its reward is the composite score, and a UCB1 exploration bonus `c·sqrt(ln N / n_i)` favours under-used arms. | `controller.py`, `engine/bandit.py` |
| **Meta-Optimizer** | It optimises *which optimizer* gets budget, over a portfolio of GA, PSO, DE and CMA-ES arranged in a two-tier island model. | `controller.py`, `optimizers/` |
| **Automated Model Selection** | The model family is one dimension of the search space (`model_type` ∈ XGBoost / RandomForest / LightGBM / ExtraTrees), so the family is chosen inside the same search loop. | `search_spaces/tabular.py`, `evaluators/` |
| **Hyperparameter Tuning** | Continuous, integer and categorical hyperparameters, plus the feature-engineering choice, are searched together, with parallel evaluation and early stopping for boosted trees. | `evaluators/tabular.py`, `models/factory.py`, `features/generic.py` |

---

## 5. Project timeline

The handbook refers to three versions of the project. Each was evaluated separately, and only results of the same version are compared directly. Every correction made between them, and why, is listed in [08c](08c-corrections-timeline.md) and explained in [08d](08d-corrections-explained.md).

| Version | When | What it is | Results |
|---|---|---|---|
| **v1** | Panel review, 19 November 2026 | The first complete system, presented at the Project Phase 2 panel review. Its numbers came from one unseeded run, with bugs in three optimizers, test rows that could overlap the search data, and an unequal retraining of the baselines. | Archived unchanged in `results/archive/2026-11-19_covertype_v1/` (git tag `v1-panel-review`); not comparable with later results ([08](08-results.md) § 9) |
| **v2** | After the panel review | The corrected system: reproducible seeding, fixed optimizers, fixed train / search / test splits with held-out test rows, and the same selection and retraining for every method. Its first full run used two datasets (Covertype and Adult) and one seed. | `results/`, published as EvoSynth-Bench on Zenodo v2.1.0 ([08](08-results.md)) |
| **v3** | After the review of 30 November 2026 | Ten improvements agreed with the project guide: a large surrogate benchmark (12 tasks × 5 seeds), external Nevergrad baselines, proper statistics over many tasks, new reward and selection options, a shared-population variant, a real-data study on four datasets, and a pre-registered confirmation run. | `results_v3/` ([08b](08b-results-v3.md)) |

---

## 6. What we found

The full v3 results, with every table and how they were produced, are in [chapter 08b](08b-results-v3.md). In short:

| Measure | Result |
|---|---|
| **Accuracy** | **Tie with the best.** On 12 benchmark tasks EvoSynth is statistically level with the best single optimizer (DE) and significantly better than Optuna TPE, Random Search, GA alone and Nevergrad's NGOpt. On four real datasets it is within 0.12 points of the best other tuner. |
| **Total compute** | **Win against the best single optimizer.** With a cost-aware reward, EvoSynth reaches the same accuracy as DE with about a quarter less training compute over the whole search, compared task by task; this held on a second, fresh set of seeds. Against PSO alone there is no consistent difference. |
| **Compute to reach a target score** | No significant win once compared task by task. |
| **Evaluations to reach a target score** | No win; mixed. |
| **Cost of the final model** | Mixed: smaller and faster on Covertype, slower on Poker Hand, similar on Adult and HIGGS. |
| **Wall-clock time** | No win. With one evaluation thread for every method, EvoSynth's search time is in the middle of the four tuners on real data; its shorter times in the earlier runs came from evaluating 8 candidates in parallel. |

**In one sentence:** EvoSynth reaches the same accuracy as the best single optimizer (DE) with about a quarter less training compute, but it does not reach a higher accuracy, and it does not yet choose the best optimizer per task better than always using DE.

---

## 7. Core claims, and where they stand

1. **Escape from premature convergence.** On Covertype, GA was promoted to Tier 2 but stalled. PSO, still in Tier 1, overtook it on UCB score (0.720 vs 0.547), and a live swap promoted PSO, which then found the winning configuration ([08](08-results.md) § 5).
2. **Dataset-agnostic feature engineering.** With no column names, generic row statistics and pairwise interactions lift Covertype test accuracy into the 93–94% range and are essential on Poker Hand (99.3% with them, 69.3% without).
3. **Efficiency.** The accuracy of the best single optimizer (DE), with about a quarter less search compute, on two independent sets of seeds ([08b](08b-results-v3.md), Table A4).
4. **Throughput.** Parallel evaluation gives a measured 6.1× speed-up on 12 threads ([08](08-results.md) § 6). This is an engineering gain that other tuners can also use, not a property of the search method.
5. **Cross-domain.** The same engine performs CNN architecture search, on Fashion-MNIST (28×28 images, 10 classes).

The v1 claims (for example 94.05% on Covertype and a 4-point lead over Optuna) are not repeated: they came from the v1 run described in § 5.

---

## 8. How this handbook is organised

**Reading paths.**

- **First-time readers and reviewers:** this chapter → [08b](08b-results-v3.md) (the latest results) → [02](02-architecture.md) (architecture) → [09](09-comparative-analysis.md) (comparison with other tools).
- **New to machine learning or evolutionary algorithms:** read [00a](00a-prerequisites-ml.md) → [00c](00c-prerequisites-evolutionary.md) after this chapter.
- **Developers:** [02](02-architecture.md) → [07](07-experiments.md), then [12](12-setup-and-usage.md) and [Commands](commands.md).
<!-- team-only -->
- **Before a review or viva:** [13](13-panel-defense-qa.md) collects the pitch, key numbers and prepared answers.
<!-- /team-only -->

| Chapter | Contents |
|---|---|
| [00a](00a-prerequisites-ml.md) Machine-learning basics | Data, features, labels and classes; parameters vs hyperparameters (each of EvoSynth's 8); decision trees, forests and boosting; train / validation / test, cross-validation, overfitting; accuracy and ROC AUC; feature engineering; prediction cost. |
| [00b](00b-prerequisites-automl.md) AutoML and search | Search spaces, configurations, evaluations and budgets; grid, random and Bayesian search; FLAML and ensembles; No Free Lunch; overtuning, confirm before select, retraining; seeds and surrogate benchmarks. |
| [00c](00c-prerequisites-evolutionary.md) Evolutionary algorithms and bandits | GA, PSO, DE and CMA-ES with worked examples; the latent space; island models and elite sharing; multi-armed bandits and UCB1; portfolios and ask/tell. |
| [02](02-architecture.md) Architecture | The repository layout, module structure, the data flow from command to final output, the order of calls in one run, the files a run writes, and the threading model. |
| [03](03-engine-internals.md) Engine internals | A line-level walkthrough of the controller (Steps 0–6): composite scoring, diversity, trend and the UCB bonus; the tier split; swaps, grace period, rollback, cooldown, injection and elite sharing; a worked example from a real Covertype run. |
| [04](04-optimizers.md) The four optimizers | The ask/tell interface and the exact GA, PSO, DE and CMA-ES implementations: operators, constants, warm starts and edge cases. |
| [05](05-search-space-and-evaluators.md) Search spaces and evaluators | The search spaces with their ranges; how latent vectors are decoded; the tabular evaluator, the CNN evaluator for architecture search and the feature engineering; early stopping. |
| [06](06-api-and-dashboard.md) Telemetry and dashboard | The live event stream, every event type, the React dashboard and the documentation site. |
| [07](07-experiments.md) Experiments | Every experiment: what it tests, its configuration, dataset, budget and protocol, and the command that produces it. |
| [08](08-results.md) Results (v2) | The first full run of the corrected system on Covertype and Adult: test scores, search times, the optimizer ablation, the engine's decisions, speed-up, prediction cost, architecture search, and what changed since v1. |
| [08b](08b-results-v3.md) Results (v3) | The latest results: the verdict on each measure, the 12-task benchmark with statistical tests, the real-data study on four datasets, ablations and the confirmation run, and step by step how they were produced. |
| [08c](08c-corrections-timeline.md) Timeline of corrections | Every correction to the code, protocol, results and claims, from v1 to v3, in order, with dates and commits. |
| [08d](08d-corrections-explained.md) The corrections explained | For each correction: what was wrong, how it was found, what changed and what it did to the results. |
| [09](09-comparative-analysis.md) Comparative analysis | EvoSynth against Optuna, FLAML, H2O AutoML, AutoGluon and Auto-sklearn; ensembling vs search; strengths, limitations and related work. |
| [10](10-paper.md) Paper, report and slides | The IEEE paper, the review report and the slide deck, section by section, and how to build them. |
| [11](11-papers.md) Papers behind EvoSynth | All 47 references, grouped by topic: what each says and how EvoSynth uses it. |
| [12](12-setup-and-usage.md) Setup and usage | Installation, datasets, every command with its options, expected outputs and runtimes, the dashboard, the experiment runner and troubleshooting. |
| [Commands](commands.md) | Every command with its options and defaults, plus common recipes. |
<!-- team-only -->
| [13](13-panel-defense-qa.md) Panel defence and viva | The pitch, key numbers, the data protocol, prepared questions and answers, the comparison with rival tools, and a pre-review checklist. |
<!-- /team-only -->

An interactive [walkthrough of one run](run-walkthrough.html) shows the 20 steps of a run; at each step that can go wrong you choose success or a failure to see what happens.

---

## 9. Glossary

| Term | Meaning in EvoSynth |
|---|---|
| **Configuration / candidate** | One choice of model family, feature engineering and hyperparameter values. |
| **Evaluation** | Training and cross-validating one configuration; the unit of the search budget. |
| **Budget** | The total number of evaluations allowed. It is shared by all optimizers, not multiplied by them. |
| **Individual** | One candidate inside the engine: a latent `vector` in `[0,1]^d`, a `fitness` (its cross-validation score in %, in the dataset's metric) and a `source_algorithm` tag such as `T2_PSO`. |
| **Latent space** | `[0,1]^d`, one dimension per hyperparameter. Optimizers work only on these vectors; evaluators decode them into real configurations. |
| **Decode** | Turning a latent vector into hyperparameter values. Categorical dimensions are binned: `idx = min(floor(z*K), K-1)`. |
| **Evaluator** | The component that trains a model for a configuration and returns its cross-validated score in percent (accuracy or ROC AUC). |
| **Tier 1 (T1)** | The competition arena: 40% of the initial population in four equal islands, one per optimizer. After promotion it keeps the two optimizers that are not in Tier 2. |
| **Tier 2 (T2)** | The working population: the two promoted optimizers, each with a larger island (its Tier 1 island plus one reserve group). |
| **Island** | The population owned by one optimizer. |
| **Composite score** | A weighted sum of min–max-normalised measures across the active optimizers: 0.30·fitness + 0.25·speed + 0.15·efficiency + 0.15·diversity + 0.15·trend. |
| **Speed / efficiency / trend / diversity** | Speed: improvement of an optimizer's best since its last scoring. Efficiency: that improvement per second of evaluation time. Trend: slope of the best over the last 3 scorings. Diversity: mean pairwise distance between an island's vectors, divided by √d. |
| **UCB bonus** | `c · sqrt(ln(total_evals) / evals_of_optimizer)` with `c = 0.1`, added to the composite score to give the UCB score. |
| **Promotion** | After the Tier 1 tournament, the two optimizers with the highest UCB scores move to Tier 2. |
| **Swap** | At a checkpoint, if the best Tier 1 UCB score beats the worst Tier 2 UCB score by more than 0.10, and cooldown and grace conditions allow it, the two optimizers trade tiers. |
| **Grace period / rollback / cooldown** | After a swap, the promoted optimizer has 5 iterations to raise the global best; if it does not, the swap is undone from a snapshot. An optimizer cannot be swapped back in for `2k` iterations. |
| **Stagnation / injection** | An island whose best did not improve since its last scoring is stagnant; some of its members are replaced by random vectors (50% in Tier 1; 20% in Tier 2 after 3 stagnant checkpoints). |
| **Elite sharing** | At each checkpoint the two Tier 2 islands trade elites: each one's worst 20% are replaced by the other's best 20%. |
| **Checkpoint (k)** | Every `k` iterations, when scoring, swapping, injection and sharing are evaluated. |
| **Confirm before select** | Re-scoring the top 5 distinct configurations with 5-fold cross-validation and selecting the best confirmed one, to counter lucky search scores. |
| **Test / search / train rows** | Each dataset's fixed split: test rows are split off first and scored once at the end; search rows are used for cross-validation; train rows for the final retraining. |
| **Retraining (refit)** | After selection, the configuration is retrained on the training rows and scored once on the held-out test rows. The same retraining is used for every tuned method. |
| **FE / `fe_strategy`** | The searchable feature-engineering choice: `none`, `stats` (row statistics) or `interactions` (pairwise products). |
| **Isolated optimizer (ablation)** | One optimizer running alone on the full budget, with no tiers, sharing or swaps. |
| **Surrogate benchmark** | A fast model (here YAHPO Gym) that predicts the score and training time a configuration would have on a real dataset, so that thousands of runs are affordable. |
| **Overtuning** | Selecting a configuration whose search score was lucky: the best test score the search had reached, minus the test score of the configuration it finally selected. |
| **Shared population** | A v3 variant in which the four optimizers breed from one common population instead of separate islands, with their shares adapted by success rate. |
| **Rank-normalised / cost-aware reward** | v3 variants of the bandit reward: ranks instead of min–max scaling, and composite score per unit of training cost. |
| **Easy / hard target** | Score levels used to measure speed: Random Search's mean final score, and the median of all methods' mean final scores, on each task. |
| **W/T/L, Holm p, critical difference** | Wins / ties / losses over tasks; a Wilcoxon test p-value corrected for multiple comparisons (Holm); the smallest difference in mean rank that a Nemenyi test calls significant. |
| **CVGS-500 / CVGS-1000** | Optimizer ablations with budgets of 500 and 1000 and a population of 40. |
| **SSE** | Server-sent events: the one-way stream from the telemetry server to the dashboard. |
| **NFL** | The No Free Lunch theorem: no optimizer is best on all problems. |
| **CASH** | Combined Algorithm Selection and Hyperparameter optimisation: choosing the model family and its hyperparameters together. |
| **NAS** | Neural Architecture Search; here, searching CNN channels, units, activation, dropout and the optimiser. |

---

## Quiz

**1.** What problem does EvoSynth address, in one sentence?
<details><summary>Answer</summary>Most tuners commit the whole budget to one search algorithm, which can stagnate on a given problem; EvoSynth runs four evolutionary optimizers and shifts the budget during the run to whichever is working, and still delivers one model.</details>

**2.** Match each word of the title to its part of the system: Dynamic Multi-Armed Bandit, Meta-Optimizer, Automated Model Selection, Hyperparameter Tuning.
<details><summary>Answer</summary>Bandit: the UCB1 ranking that decides promotion and swaps. Meta-optimizer: it manages other optimizers (GA, PSO, DE, CMA-ES). Model selection: the `model_type` dimension. Hyperparameter tuning: the remaining dimensions of the 8-D latent space.</details>

**3.** Put the seven stages in order: Tier 1 tournament; selection, output and observability; problem definition and latent mapping; Tier 2 exploitation and safeguards; two-tier split; meta-control and promotion; parallel initialisation.
<details><summary>Answer</summary>Problem definition → parallel initialisation → two-tier split → Tier 1 tournament → meta-control and promotion → Tier 2 exploitation → selection and output.</details>

**4.** With N = 40, how many individuals go to Tier 1, how many per island, and how large is each reserve group?
<details><summary>Answer</summary>Tier 1: 16 (40%), 4 per island; reserve: 24 in two groups of 12.</details>

**5.** Why is the tier split stratified rather than "best 40% to Tier 1"?
<details><summary>Answer</summary>So every island and reserve group starts with the same mix of good and weak members; no optimizer gets a head start, and the competition measures the algorithms rather than their starting points.</details>

**6.** Why is EvoSynth not an ensemble?
<details><summary>Answer</summary>The four algorithms only cooperate during the search; the output is one model, so prediction costs one model's time and memory.</details>

**7.** What are v1, v2 and v3, and why are v1's numbers not compared with the later ones?
<details><summary>Answer</summary>v1 is the system presented at the 19 November panel review; v2 is the corrected system and its first full run; v3 adds the improvements agreed on 30 November and a much larger evaluation. v1's numbers came from one unseeded run with optimizer bugs, possible test/search overlap and unequal retraining of the baselines.</details>

**8.** What is EvoSynth's main measured advantage in v3, and what is it not?
<details><summary>Answer</summary>With a cost-aware reward, it reaches the same accuracy as the best single optimizer (DE) with about a quarter less training compute, compared task by task and confirmed on fresh seeds. It is not a higher accuracy, and it is not faster to a target.</details>
