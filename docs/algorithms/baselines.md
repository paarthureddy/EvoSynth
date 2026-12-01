# Baselines

EvoSynth is compared with standard tuners and with each of its own optimizers running alone. None of these is part of the portfolio.

## The rule: same treatment

Every tuned baseline uses the same search space, the same evaluator, the same budget, the same [confirm-before-select](/concepts/selection) and the same refit as EvoSynth. Only the search strategy differs, so differences in the results come from the search.

## The baselines

| Baseline | What it is | Where it is used |
|---|---|---|
| **Each optimizer alone** (GA, PSO, DE, CMA-ES) | One of the portfolio's optimizers with the whole budget: no tiers, no sharing, no injection | Benchmark; ablation on real data |
| **Random search** | Uniform random vectors in [0,1]<sup>d</sup> | Benchmark and real data |
| **Optuna TPE** | Optuna's Tree-structured Parzen Estimator, a Bayesian optimizer, over the same latent space | Benchmark and real data |
| **Nevergrad NGOpt** | Nevergrad's optimizer *selector*: it picks an algorithm from the dimension, budget and variable types, using rules derived from large benchmarks. The closest existing method to EvoSynth's idea | Benchmark and real data |
| **Nevergrad DE, PSO, CMA** | Nevergrad's TwoPointsDE, PSO and CMA | Benchmark |
| **FLAML** | Microsoft's AutoML library with its own search and refit, given the same wall-clock time as EvoSynth | Real data |
| **Untuned defaults** | XGBoost, LightGBM, Random Forest and ExtraTrees with library defaults | Real data |

## Nevergrad's two parametrizations

`[optimizers.nevergrad] parametrization` decides how Nevergrad sees the space:

* **`typed`** (default): each hyperparameter with its real type (a choice, a log-scale or linear range, an integer). Candidates are encoded back to the same latent vector, so the evaluator is unchanged. This lets NGOpt choose its algorithm from the true variable types.
* **`array`**: the plain [0,1]<sup>d</sup> array that EvoSynth sees. In the pilot study NGOpt then picked COBYLA, a local method, on the 39-dimensional space and did poorly; that is why `typed` became the default.

Neither is better everywhere (typed NGOpt was worse on the `ranger` tasks, typed CMA better), so the main study ran both, as `ng_*` and `ng_*__array`.

## Fair comparisons on real data

* Random search and Optuna get the same number of evaluations as EvoSynth (500).
* FLAML gets the same wall-clock time as the EvoSynth run it is compared with.
* **Timing needs equal parallelism.** Random search and Optuna evaluate one configuration at a time; EvoSynth evaluates in parallel by default. Search times are only comparable when EvoSynth also uses one thread (`--set run.max_workers=1`). The reported real-data times do this; earlier comparisons did not ([Corrections and History](/results/history)).

## Commands

```bash
evosynth baselines --test all --dataset covertype            # defaults, random, optuna, flaml
evosynth baselines --test random --trials 500
evosynth baselines --test optuna --trials 500                # resumes from its SQLite study
evosynth baselines --test flaml --time-budget 900
.venv\Scripts\python -m evosynth baselines --test ngopt --trials 500
.venv\Scripts\python -m evosynth bench --methods ga,pso,de,cmaes,random,optuna_tpe,ng_ngopt,ng_de,ng_pso,ng_cma
```

## How they did

On the benchmark, EvoSynth was significantly more accurate than Optuna TPE, random search, GA alone and NGOpt, and statistically level with DE and PSO alone ([Surrogate Benchmark](/results/benchmark)). On real data, FLAML was best on Adult and HIGGS, where an untuned LightGBM (80.16) also beat every tuner on HIGGS ([Real-Data Study](/results/real-data)).
