# 11 — Papers Behind EvoSynth

Every method, baseline, model, dataset and library that the paper (`paper/paper.tex`) and the review report (`paper/report.tex`) use is backed by a citation. This chapter lists all 43 references once. For each one it gives what the work says and how EvoSynth uses it. The review slides (`paper/slides.tex`) list only the ten recent papers of section 1.

**How the reference lists are organised.** Each document's bibliography is split into groups. Within a group, references appear in the order they are first cited.

| Group | What goes in it |
|---|---|
| Research Papers | Journal articles |
| Conference Papers | Papers in conference or workshop proceedings |
| Books and Book Chapters | Books and chapters in edited books |
| Datasets | Datasets cited as a repository entry, not through a paper |
| Preprints | arXiv papers that have not appeared in a journal or conference |

The **Cited in** column below says which documents list the reference (P = paper, R = report, S = slides).

| Document | References | What it lists |
|---|---|---|
| Paper | 42 | Everything it uses, and the related work it discusses |
| Report | 43 | The same, plus TabArena in its literature table |
| Slides | 10 | Only the ten recent papers (the literature review) |

**What is deliberately not cited.**
- Textbook concepts and standard statistical tests: cross-validation, ROC AUC, stacking, convolutional neural networks, and the Friedman, Wilcoxon and Holm procedures. Demšar (2006), which recommends and explains these tests for comparing methods over many datasets, is cited for them.
- Datasets EvoSynth supports but did not use in the reported experiments: MiniBooNE, Airlines and Jannis.
- Tools mentioned only as future work, such as Ray.
- FastAPI, React, Vite, Tailwind, ConfigSpace and Nevergrad's library itself, which have no citable paper of their own (NGOpt is cited through Meunier et al. 2022).

---

## 1. The ten recent papers (2024–2026): the literature review

These ten form the literature review in the report (one table row each), the core of the related-work section in the paper, and the whole reference slide of the deck. Each one was checked against the paper's own text (abstract, introduction and conclusion) in November 2026.

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Rezaei Balef, Vernade, Eggensperger (2025)**, *Put CASH on Bandits: A Max K-Armed Problem for AutoML*, NeurIPS 2025. Conference. | Treats CASH as a bandit problem. Each arm is one model class with its own HPO run, and the MaxUCB algorithm picks which arm gets the next HPO iteration. Because the arms care about the *best* score rather than the average, it is a "max k-armed" bandit. It beats searching the combined space on four AutoML benchmarks. Its stated limitation is that it assumes rewards are stationary. | The closest recent work. Both use a UCB-style bandit to split a tuning budget. The difference is what an arm is. In MaxUCB an arm is a **model class** with one fixed tuner. In EvoSynth an arm is an **optimizer** (GA, PSO, DE, CMA-ES), and every optimizer searches the same joint space. Named in future work as a baseline to compare against. | P, R, S |
| **Guo et al. (2024)**, *Deep Reinforcement Learning for Dynamic Algorithm Selection: A Proof-of-Principle Study on Differential Evolution*, IEEE Trans. SMC: Systems 54(7). Journal. | RL-DAS: a deep-RL agent, trained offline with PPO, switches between several DE variants during one run, based on landscape and algorithm features. A context memory restores each variant's internal state when it is switched back in. | Evidence that switching optimizers *during* a run can pay off. RL-DAS's context restoration is the same idea as EvoSynth's swap with rollback. Two contrasts: EvoSynth needs **no offline training** (UCB1 learns within the run), and it switches between different families rather than variants of one. | P, R, S |
| **Ma, Guo, Gong, Zhang, Tan (2025)**, *Toward Automated Algorithm Design: A Survey and Practical Guide to Meta-Black-Box-Optimization*, IEEE Trans. Evol. Comput. Journal. | Surveys "MetaBBO": using learning (RL, supervised, neuroevolution, LLMs) to select, configure or generate optimization algorithms. | Places EvoSynth within *dynamic algorithm selection*, at the simple end: an online bandit rather than a learned meta-policy. | P, R, S |
| **Črepinšek et al. (2025)**, *Overcoming Stagnation in Metaheuristic Algorithms with MsMA's Adaptive Meta-Level Partitioning*, Mathematics 13(11). Journal. | MsMA wraps any metaheuristic, watches it from outside, and reallocates its remaining evaluation budget when progress stalls. | Supports EvoSynth's stagnation handling: random members are injected into islands that stop improving, and budget moves away from stalled optimizers. MsMA does this for one algorithm on benchmark functions; EvoSynth across four optimizers on HPO. | P, R, S |
| **Franceschi et al. (2025)**, *Hyperparameter Optimization in Machine Learning*, Foundations and Trends in ML 18(6). Journal. | A 140-page monograph covering random, bandit-, model-, population- and gradient-based HPO. | General reference for what HPO is and for the families EvoSynth combines. | P, R, S |
| **Alcobaça & de Carvalho (2026)**, *A Literature Review on Automated Machine Learning*, Artificial Intelligence Review 59. Journal. | A systematic review of AutoML literature reviews. | Background survey for the AutoML field. | P, R, S |
| **Schneider, Bischl, Feurer (2025)**, *Overtuning in Hyperparameter Optimization*, AutoML Conf 2025. Conference. | Defines **overtuning**: optimizing a noisy validation score too hard picks a configuration that generalizes worse. It is common, usually mild, and in about 10% of cases the chosen configuration is worse than the default. | The reason for **confirm-before-select**, and the definition of the overtuning measure in the v3 benchmark (chapter 08b). | P, R, S |
| **Nagler, Schneider, Bischl, Feurer (2024)**, *Reshuffling Resampling Splits Can Improve Generalization of HPO*, NeurIPS 2024. Conference. | Drawing new train/validation splits for each configuration often generalizes better than fixed splits. | Second backing for the confirmation step: how configurations are scored and selected changes what you get on test data. | P, R, S |
| **Erickson et al. (2025)**, *TabArena: A Living Benchmark for ML on Tabular Data*, NeurIPS 2025 Datasets & Benchmarks. Conference. | 16 models on 51 tabular datasets; tuning plus post-hoc ensembling gives the best accuracy. | In the report's literature table and on the slides: top tabular accuracy comes from ensembles, which cost inference time; EvoSynth delivers one model. The v3 paper no longer discusses ensembling, so it does not cite it. | R, S |
| **Benjamins et al. (2025)**, *carps: A Framework for Comparing N Hyperparameter Optimizers on M Benchmarks*, arXiv. Preprint. | A framework with 3,336 HPO tasks and 26 optimizer variants, plus representative task subsets. | Future work: more tasks for statistical power. The v3 benchmark has 12 tasks, which gives the tests little power. | P, R, S |

---

## 2. Hyperparameter optimization foundations and the tuners compared

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Feurer & Hutter (2019)**, *Hyperparameter Optimization*, chapter in *Automated Machine Learning* (Springer). Book chapter. | Standard definition of HPO as black-box optimization of a validation score. | Definition of the problem. | P, R |
| **Bischl et al. (2023)**, *Hyperparameter Optimization: Foundations, Algorithms, Best Practices, and Open Challenges*, WIREs DMKD 13(2). Journal. | A review of HPO families and practical advice on resampling, budgets and evaluation. | Background for HPO and for the evaluation practice. | P, R |
| **Thornton et al. (2013)**, *Auto-WEKA*, KDD 2013. Conference. | Defines **CASH** (combined algorithm selection and hyperparameter optimization). | EvoSynth solves CASH: on real data the model family is a dimension of the same vector as the hyperparameters; the YAHPO `rbv2_super` tasks are CASH spaces too. | P, R |
| **Bergstra & Bengio (2012)**, *Random Search for Hyper-Parameter Optimization*, JMLR 13. Journal. | Random search beats grid search when few hyperparameters matter, and is a strong baseline. | The **random search** baseline in the benchmark and on real data. | P, R |
| **Bergstra et al. (2011)**, *Algorithms for Hyper-Parameter Optimization*, NeurIPS 2011. Conference. | Introduces **TPE** Bayesian optimization. | TPE is the sampler of the **Optuna TPE** baseline. | P, R |
| **Hutter, Hoos, Leyton-Brown (2011)**, *SMAC*, LION 5. Conference. | Bayesian optimization with random-forest surrogates. | Example of a model-based single-strategy tuner. | P, R |
| **Akiba et al. (2019)**, *Optuna*, KDD 2019. Conference. | Define-by-run HPO framework with TPE and CMA-ES samplers. | **Optuna TPE** baseline. On the benchmark EvoSynth is significantly more accurate (Holm p = 0.029). | P, R |
| **Wang et al. (2021)**, *FLAML: A Fast and Lightweight AutoML Library*, MLSys 2021. Conference. | Cost-frugal search with learner selection. | **FLAML** baseline on real data, given EvoSynth's 8-thread search time. Best on Adult and HIGGS. | P, R |

---

## 3. The four optimizers in the portfolio

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Holland (1975)**, *Adaptation in Natural and Artificial Systems*. Book. | Founding work on **genetic algorithms**. | The **GA** optimizer (tournament selection, crossover, mutation). | P, R |
| **Kennedy & Eberhart (1995)**, *Particle Swarm Optimization*, ICNN'95. Conference. | **PSO**: particles move under inertia and attraction to personal and global bests. | The **PSO** optimizer. Alone, it was the best single optimizer on 6 of the 12 benchmark tasks. | P, R |
| **Storn & Price (1997)**, *Differential Evolution*, J. Global Optimization 11. Journal. | **DE**: mutation from scaled differences of population members. | The **DE** optimizer. Alone, it had the best mean rank on the benchmark, which makes it the reference for EvoSynth's compute claim. | P, R |
| **Hansen & Ostermeier (2001)**, *Completely Derandomized Self-Adaptation in Evolution Strategies*, Evolutionary Computation 9(2). Journal. | **CMA-ES**: samples from a multivariate normal and adapts its covariance matrix. | The **CMA-ES** optimizer, through the `cma` library. | P, R |

---

## 4. Bandits, algorithm selection and portfolios

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Wolpert & Macready (1997)**, *No Free Lunch Theorems for Optimization*, IEEE TEVC 1(1). Journal. | Averaged over all problems, every optimizer performs the same. | The motivation: the best optimizer for a task cannot be known in advance. | P, R |
| **Auer, Cesa-Bianchi, Fischer (2002)**, *Finite-Time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47. Journal. | Introduces **UCB1** and its exploration bonus. | EvoSynth's bandit: `U_i = R_i + c·sqrt(ln N_total / n_i)`, c = 0.1, where R_i is the composite or cost-aware reward. | P, R |
| **Peng et al. (2010)**, *Population-Based Algorithm Portfolios*, IEEE TEVC 14(5). Journal. | Splits a fixed budget among several EAs on separate subpopulations that exchange individuals. | The prior design of EvoSynth's **island mode**. | P, R |
| **Vrugt & Robinson (2007)**, *AMALGAM*, PNAS 104(3). Journal. | Several search methods create offspring from one shared population; each method's share adapts to how many of its offspring survive. | The basis of EvoSynth's **shared-population mode**: the same survival-share credit, fed to the UCB1 bandit. | P, R |
| **Meunier et al. (2022)**, *Black-Box Optimization Revisited (NGOpt)*, IEEE TEVC 26(3). Journal. | Nevergrad's NGOpt picks an optimizer with rules derived from massive benchmarking. | **Baseline** in v3: NGOpt and Nevergrad's DE, PSO and CMA, each with a typed and an array parametrization. EvoSynth is significantly more accurate than NGOpt (Holm p = 0.008). | P, R |

---

## 5. Island models

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Alba & Tomassini (2002)**, *Parallelism and Evolutionary Algorithms*, IEEE TEVC 6(5). Journal. | Island models: separate populations with occasional migration keep diversity and parallelise well. | EvoSynth's two-tier island mode; each island belongs to a different optimizer, and the Tier 2 islands exchange their top 20%. | P, R |

---

## 6. Benchmarks and statistics (new in v3)

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Pfisterer et al. (2022)**, *YAHPO Gym — An Efficient Multi-Objective Multi-Fidelity Benchmark for HPO*, AutoML Conf 2022. Conference. | Surrogate models of real HPO runs answer a configuration in milliseconds, so many tasks and seeds become affordable. | The **main evidence**: 12 classification tasks (6 `rbv2_super`, 3 `rbv2_xgboost`, 3 `rbv2_ranger`), with calibrated noise added (chapter 08b). | P, R |
| **Binder, Pfisterer, Bischl (2020)**, *Collecting Empirical Data About Hyperparameters for Data Driven AutoML*, ICML AutoML Workshop. Conference (workshop). | The rbv2 collection of real training runs over many OpenML tasks and learners. | The data YAHPO's rbv2 surrogates were trained on; YAHPO asks users to cite it. | P, R |
| **Hansen et al. (2021)**, *COCO: A Platform for Comparing Continuous Optimizers in a Black-Box Setting*, Optimization Methods and Software 36(1). Journal. | The standard benchmarking platform for black-box optimizers; defines the expected running time to a target. | **ERT**: compute spent until a target score, counting failed runs with their whole budget, compared task by task (`bench_compute.md`). | P, R |
| **Demšar (2006)**, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7. Journal. | Recommends mean ranks with the Friedman test and the Nemenyi post-hoc test, and the Wilcoxon signed-rank test for pairs, when comparing methods over many datasets. | The whole statistical procedure: mean ranks, Friedman, Nemenyi critical difference, Wilcoxon over tasks with Holm correction. | P, R |

---

## 7. Models in the search space

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Chen & Guestrin (2016)**, *XGBoost*, KDD 2016. Conference. | Scalable regularised gradient-boosted trees. | Model-family choice on real data. | P, R |
| **Ke et al. (2017)**, *LightGBM*, NeurIPS 2017. Conference. | Fast gradient boosting with histogram splits and leaf-wise growth. | Model-family choice; `min_child_weight` raised to 0.1 to fix the Poker Hand instability. | P, R |
| **Breiman (2001)**, *Random Forests*, Machine Learning 45. Journal. | Bagged decision trees with random feature subsets. | Model-family choice. | P, R |
| **Geurts, Ernst, Wehenkel (2006)**, *Extremely Randomized Trees*, Machine Learning 63. Journal. | Trees with random split thresholds. | Model-family choice; selected on Covertype. | P, R |

---

## 8. Datasets

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Blackard & Dean (1999)**, Computers and Electronics in Agriculture 24(3). Journal. | Origin of the **Forest Covertype** data. | Real case study: 581,012 rows, 54 features, 7 classes, accuracy. | P, R |
| **Kohavi (1996)**, *Scaling Up the Accuracy of Naive-Bayes Classifiers*, KDD 1996. Conference. | Origin of the **Adult** (census income) data. | Real case study: 48,842 rows, binary, ROC AUC. | P, R |
| **Cattral & Oppacher (2007)**, *Poker Hand*, UCI Machine Learning Repository. Dataset. | Poker hands described by five cards; 10 hand classes, some extremely rare. | Real case study (accuracy), in OpenML's version (task 1569): 1,025,000 rows and 9 classes, the rarest with 17 rows in the whole set. Its rare classes exposed the LightGBM instability fixed in v3. *Check the DOI on the UCI page before submission.* | P, R |
| **Baldi, Sadowski, Whiteson (2014)**, *Searching for Exotic Particles in High-Energy Physics with Deep Learning*, Nature Communications 5. Journal. | Origin of the **HIGGS** data: 11 million simulated collision events, binary signal vs background. | Real case study (ROC AUC), on OpenML's 98,050-row subset (data set 23512); FLAML and untuned LightGBM beat every tuner there. | P, R |
| **Xiao, Rasul, Vollgraf (2017)**, *Fashion-MNIST*, arXiv. Preprint. | 70,000 28×28 clothing images in 10 classes. | The NAS demonstration (81.8% validation accuracy with 160 evaluations). | P, R |

---

## 9. Software

| Reference | What it says | How EvoSynth uses it | Cited in |
|---|---|---|---|
| **Pedregosa et al. (2011)**, *Scikit-learn: Machine Learning in Python*, JMLR 12. Journal. | The scikit-learn library. | Random forest, extra trees, cross-validation and preprocessing. | P, R |
| **Paszke et al. (2019)**, *PyTorch*, NeurIPS 2019. Conference. | The PyTorch deep-learning library. | CNN evaluator for the NAS demonstration. | P, R |

---

## 10. Removed in v3

The v3 paper and report were rewritten around online selection among evolutionary optimizers, so references that only supported the v2 framing went, and the reference lists were trimmed (1 December 2026):

| Removed | Why |
|---|---|
| H2O AutoML, AutoGluon-Tabular | They backed the ensembling contrast of the v2 "complete AutoML system" framing, which v3 dropped. |
| Population-based training, regularized evolution, NAS with RL | Background for population-based HPO and NAS; the v3 paper keeps NAS as a one-paragraph demonstration. |
| Hyperband, auto-sklearn, Rice (1976), Kerschke et al. (2019), Fialho et al. (2010) | Related-work background only; dropped to shorten the list. The paper's related work still covers algorithm selection and portfolios through PAP, AMALGAM, NGOpt, RL-DAS and MaxUCB. |
| Friedman (1937), Wilcoxon (1945), Holm (1979) | Standard statistical tests, treated like cross-validation and ROC AUC; Demšar (2006) is cited for the procedure. |

---

## Quiz

<details><summary>1. Which recent paper is closest to EvoSynth, and what is the key difference?</summary>

MaxUCB (Rezaei Balef et al., NeurIPS 2025). Both use a UCB-style bandit to split an HPO budget. In MaxUCB the arms are model classes, each with one fixed tuner; in EvoSynth the arms are four optimizers that all search the same space.
</details>

<details><summary>2. Which two papers are the prior designs of EvoSynth's two controller modes?</summary>

Population-based algorithm portfolios (Peng et al. 2010) for the island mode, and AMALGAM (Vrugt & Robinson 2007) for the shared-population mode. That is why the paper says combining optimizers is not new; its contribution is the evaluation.
</details>

<details><summary>3. Why are YAHPO Gym and the rbv2 paper both cited?</summary>

YAHPO Gym provides the surrogate benchmark that is the main evidence; its rbv2 surrogates were trained on the rbv2 collection of real runs, and YAHPO asks users to cite both.
</details>

<details><summary>4. Why does the paper cite COCO and Demšar?</summary>

COCO defines the expected running time (ERT) used to compare compute to a target task by task. Demšar recommends the statistical procedure: mean ranks, Friedman and Nemenyi over many datasets, and Wilcoxon for pairs; Holm correction is applied on top.
</details>
