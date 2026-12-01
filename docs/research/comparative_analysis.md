# Comparison with AutoML Tools

How EvoSynth relates to existing work, and how it compares when measured under the same protocol.

## Closest prior work

Combining optimizers is not new. EvoSynth's two modes follow known designs:

| Work | What it does | How EvoSynth differs |
|---|---|---|
| Population-based algorithm portfolios (Peng et al., 2010) | Splits a budget among evolutionary algorithms on separate subpopulations that exchange individuals | The design behind EvoSynth's island mode; EvoSynth adds a UCB1 bandit, tiers, swaps with rollback and a cost-aware reward, and applies it to hyperparameter optimization |
| AMALGAM (Vrugt & Robinson, 2007) | Several methods create offspring from one population; shares follow offspring survival | The design behind EvoSynth's shared mode, with the survival credit fed to UCB1 |
| NGOpt (Meunier et al., 2022) | Chooses one optimizer up front, with rules learned from large benchmarks | Measured: EvoSynth is significantly more accurate on the benchmark (mean rank 5.17 against 14.92, Holm p = 0.008) |
| RL-DAS (Guo et al., 2024) | A reinforcement-learning agent, trained offline, switches between DE variants during a run | EvoSynth needs no offline training and switches between optimizer families |
| MaxUCB (Rezaei Balef et al., 2025) | A bandit over model classes, each with its own tuner | EvoSynth's arms are optimizers searching one joint space; not compared yet |

The contribution is therefore the measurement: does an online portfolio pay off for hyperparameter optimization, and in what?

## Measured comparison

On 12 surrogate tasks × 5 seeds, and four real datasets:

| Compared with | Accuracy | Compute | Time |
|---|---|---|---|
| DE alone (the best single optimizer) | Level | **About a quarter less**, replicated on fresh seeds | — |
| PSO alone | Level | No consistent difference | — |
| GA alone, Optuna TPE, random search, NGOpt | **Significantly better** (Holm p 0.008–0.029) | Similar to Optuna and random search | Real data, one thread each: EvoSynth 125 min in total, Optuna 113, NGOpt 126, random search 142 |
| FLAML (real data) | Better on Covertype and Poker Hand; FLAML best on Adult and HIGGS | — | Same wall time by design |
| The per-task oracle (best of the four optimizers on each task) | Worse: EvoSynth does not pick the best optimizer per task | — | — |

## AutoML tools

| Tool | Approach | Relation to EvoSynth |
|---|---|---|
| **FLAML** (Microsoft) | Cost-frugal local search: starts from cheap configurations and climbs along low-cost directions | One search strategy; fast on smooth problems. Measured: 92.53% on Covertype (1.4 points below the tuned searches), 93.13 ROC AUC on Adult (the best on that dataset) |
| **Optuna** | Define-by-run API with TPE or CMA-ES samplers and pruning | A study commits to one sampler; trials are independent. Measured: level with EvoSynth on real data, significantly below it on the benchmark |
| **AutoGluon** (Amazon) | Stacks and ensembles many default models in layers | Optimises the final ensemble rather than the search; delivers many models |
| **H2O AutoML** | A fixed portfolio of model families with random grid search, then stacked ensembles | Portfolio of *models*, not of search strategies; delivers an ensemble |
| **Auto-sklearn 2.0** | Bayesian optimization with random-forest surrogates, meta-learned warm starts, post-hoc ensemble | One surrogate-based strategy; delivers an ensemble |
| **Random search** | Uniform sampling, no feedback | A strong baseline on easy spaces: tied with EvoSynth on Covertype, significantly below it on the benchmark |

## Search portfolio versus ensembling

Ensembles combine the **predictions** of M trained models; EvoSynth combines M **search strategies** and delivers one model.

| | Ensembles (AutoGluon, H2O, Auto-sklearn) | EvoSynth |
|---|---|---|
| Where the multiplicity is used | At prediction time | During the search only |
| Deliverable | Many models | One model (or one CNN) |
| Prediction cost | Every query runs all M models | That of the selected model: measured 0.26 ms per row (Adult, XGBoost) to 12.5 ms (Covertype, ExtraTrees) |
| Model size | Typically large, from many members | Measured 0.4 MB (Adult) to 470 MB (Covertype) |
| Explanation | Harder: many models and a meta-learner | One model |

EvoSynth's low prediction cost comes from not being an ensemble, not from anything it does at prediction time, and its search does not trade accuracy for size: on Covertype the most accurate model is a 470 MB forest. Whether a stacked ensemble would be more accurate on these datasets was not tested.

## Capabilities

| Capability | FLAML | Optuna | AutoGluon / H2O | Auto-sklearn | NGOpt | **EvoSynth** |
|---|---|---|---|---|---|---|
| Search strategies at once | 1 | 1 per study | 1 + stacking | 1 | 1 (chosen up front) | **4, with budget moved during the run** |
| Live strategy switching | No | No | No | No | No | **Yes: swaps with rollback, or bandit-set shares** |
| Sharing between strategies | — | — | — | — | — | **Elite exchange, or one shared population** |
| Cost-aware allocation | Cost-frugal search | No | No | No | No | **Optional reward per unit of cost** |
| Model family as part of the search | Yes | Via a categorical | Trains all | Pipelines | Via a categorical | **Yes, one gene** |
| Searchable feature engineering | Limited | Manual | Built in | Fixed preprocessors | — | **Yes, dataset-agnostic gene** |
| Architecture search | No | Custom objective | Limited | No | Custom objective | **CNNs, same engine** |
| Deliverable | 1 model | 1 model | Ensemble | Ensemble | 1 model | **1 model** |
| Live observability | Logs | Dashboard (polling) | Leaderboard | Tables | Logs | **Event stream and live dashboard** |

## Strengths and limitations

**Strengths**
1. No need to choose an optimizer in advance: EvoSynth matches the best single optimizer, which changes from task to task.
2. About a quarter less training compute than DE at the same accuracy, replicated on fresh seeds.
3. Significantly more accurate than Optuna TPE, random search and NGOpt on the benchmark.
4. One model out, with no prediction-time penalty.
5. A single encoding lets continuous optimizers choose model families and other categorical options.
6. Every decision is logged and observable live.

**Limitations**
1. Not more accurate than DE or PSO alone, and no per-task choice better than always running DE.
2. No wall-clock advantage at equal parallelism.
3. Tabular data and small CNNs only; one machine; no multi-fidelity scheduling.
4. Inactive dimensions drift when a forest is selected.
5. The search optimises accuracy only, not model size or latency.

See [Limitations](/results/limitations) for the full list.
