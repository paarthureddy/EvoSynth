# EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for Hyperparameter Optimization

<p align="center">
  <img src="./docs/public/logo.png" alt="EvoSynth Logo" width="220" />
</p>

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18+-61dafb.svg)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> Which optimizer suits a hyperparameter-tuning problem is known only after trying them all. **EvoSynth** runs four evolutionary optimizers (GA, PSO, DE and CMA-ES) on the same search space and lets a **UCB1 multi-armed bandit** move the evaluation budget, online, to whichever is making progress. The optimizers either compete on islands in two tiers or share one population, and the best candidates are re-scored before the final pick. On 12 benchmark tasks it is as accurate as the best single optimizer, without knowing in advance which one that is, and uses about a quarter less training compute than it.

| Resource | Link |
| :--- | :--- |
| Documentation site | [evosynth-2027.github.io/evosynth-docs](https://evosynth-2027.github.io/evosynth-docs/) |
| Results report (v3) | [results_v3/REPORT.md](results_v3/REPORT.md) · every table and how it was produced: [handbook/08b-results-v3.md](handbook/08b-results-v3.md) |
| Paper, review report and slides (LaTeX) | [paper/](paper/README.md) |
| Real-data splits and the v2 and v3 run records (EvoSynth-Bench v3.0.0) | Zenodo [10.5281/zenodo.23645119](https://doi.org/10.5281/zenodo.23645119) (all versions; v3.0.0: [10.5281/zenodo.24728489](https://doi.org/10.5281/zenodo.24728489)) · [GitHub](https://github.com/laddasiddharth/EvoSynth-Bench) |
| Every command | [docs/guide/commands.md](docs/guide/commands.md) |
| Project handbook | [handbook/](handbook/README.md), starting with [01-overview.md](handbook/01-overview.md) |

---

## 🔄 How It Works

<p align="center">
  <img src="./docs/public/arch_v3.png" alt="EvoSynth system architecture: search space and evaluation, portfolio controller (islands or shared population), credit assignment with the UCB1 bandit, selection and output" width="100%" />
</p>

1. **Search space and evaluation.** Every configuration is a vector in $[0,1]^d$: numbers are decoded linearly or on a log scale, choices by bins, so the four optimizers search the same vectors. The evaluator returns a score and a cost: cross-validation and measured seconds on real data, or a surrogate prediction with calibrated noise and predicted training time on the benchmarks.
2. **Portfolio controller**, in one of two modes:
   - **Islands in two tiers.** 40% of the initial population forms four islands (one per optimizer); the two with the highest bandit score are promoted to Tier 2 and take over the 60% reserve. A Tier 1 optimizer that overtakes a Tier 2 one by more than 0.10 is swapped in, and the swap is rolled back if it does not improve the best within five iterations. Tier 2 islands exchange their best 20%.
   - **One shared population** (AMALGAM-style). Each generation the four optimizers create offspring from the same population in shares set by the bandit; the best survive, and an optimizer's credit is the share of its offspring that survived.
3. **Credit assignment.** A composite reward (fitness 0.30, speed 0.25, efficiency 0.15, diversity 0.15, trend 0.15), optionally divided by each optimizer's relative cost per evaluation (the **cost-aware reward**), plus the UCB1 exploration bonus $c\sqrt{\ln N / n_i}$ with $c = 0.1$, decides the allocation.
4. **Confirm before select.** The five best distinct configurations are re-scored with 5-fold cross-validation, so the final pick is not just the luckiest noisy score. On real data the selected configuration is refitted once and scored once on held-out test rows; the output is a single model.

Every decision is logged and can be watched live on the dashboard.

---

## 📊 Results (v3)

**The question.** Does an online portfolio of evolutionary optimizers match the best single one without knowing it in advance, and in what does it pay: accuracy, compute or time? Combining optimizers is not new (population-based algorithm portfolios, AMALGAM); the contribution is measuring whether it pays off in HPO.

**Main evidence:** 12 surrogate tasks from YAHPO Gym (6 `rbv2_super` with 39 dimensions, 3 `rbv2_xgboost` with 15, 3 `rbv2_ranger` with 9), noise of σ = 0.36 points calibrated on real data, 500 evaluations, 5 seeds, 18 methods: 1,080 runs. Statistics over tasks with Holm correction; compute compared task by task.

| | Result |
| :--- | :--- |
| **Accuracy** | Statistically indistinguishable from the best single optimizer (**DE**, mean rank 3.83; EvoSynth cost-aware 5.17) and from PSO. **Significantly better** than Optuna TPE, random search, GA alone and Nevergrad's NGOpt (Holm p 0.008–0.029, 10–11 of 12 tasks each) |
| **Compute** | **About a quarter less training compute than DE at the same accuracy**: 0.77× per task (lower on 11 of 12 tasks, p = 0.002, score −0.01 points). **Replicated** on fresh seeds 5–9 under a rule fixed before running: 0.73× (10 of 12, p = 0.034), score −0.06 points (p = 0.11) |
| Compute to reach a target score | No significant saving against DE, PSO or Optuna |
| Against PSO alone | No consistent difference in accuracy or compute |
| Per-task selection | EvoSynth matches the best optimizer on average; it does not pick the best optimizer per task (PSO was best on 6 tasks, DE on 5, GA on 1) |

**Real-data case study** (seed 42; held-out test score in % / search minutes with **one evaluation thread** for every tuner, 500 evaluations):

| Method | Covertype (accuracy) | Adult (ROC AUC) | Poker Hand (accuracy) | HIGGS (ROC AUC) |
| :--- | :---: | :---: | :---: | :---: |
| Best untuned model | 89.77 | 92.92 | 75.92 | 80.16 |
| FLAML | 92.53 | **93.13** | 94.96 | **80.87** |
| Random search | 93.89 / 42 | 92.98 / 19 | 99.30 / 39 | 79.72 / 42 |
| Optuna TPE | 93.87 / 50 | 92.95 / 3 | **99.43** / 51 | 79.34 / 8 |
| Nevergrad NGOpt | **93.95** / 49 | 92.93 / 14 | 99.27 / 26 | 79.59 / 37 |
| **EvoSynth** (cost-aware) | 93.85 / 49 | 92.96 / 6 | 99.22 / 36 | 79.66 / 33 |

- EvoSynth is within 0.21 points of the best other tuner on every dataset; with one seed, these differences are ties.
- **No wall-clock win:** with one thread each, its total search time (125 min) is between Optuna's (113) and random search's (142). Its parallel evaluation (about 6× on 12 threads) is an engineering speed-up other tuners can also use.
- On HIGGS, FLAML and untuned LightGBM beat every tuner (10,000 search rows overfit). Without the feature-engineering choice, EvoSynth loses 1.3 points on Covertype and 30 on Poker Hand.

**Limitations:** surrogate scores and costs; 12 tasks give the tests little power; the compute advantage is against DE only; one seed on real data; on real data the cost-aware reward uses measured time, so the search path depends on the machine.

> **Correction.** The first v3 results report claimed "2.5–4× less compute to target than DE". That figure pooled all 12 tasks, so a few expensive tasks dominated it; compared task by task it does not hold. All figures above are per task. The v2 results (Covertype and Adult, one seed) are in [handbook/08-results.md](handbook/08-results.md).

---

## 📂 Repository Structure

```text
EvoSynth/
├── pyproject.toml                # Package metadata, pinned dependencies, `evosynth` command
├── settings/                     # EVERY tunable value (TOML), one file per topic + README index
│   ├── engine.toml               # Budget, tiers, population mode, bandit (c, reward), composite, safeguards
│   ├── optimizers.toml           # GA / PSO / DE / CMA-ES constants; Nevergrad parametrization
│   ├── search_spaces.toml        # Model families, FE strategies, hyperparameter ranges
│   ├── evaluation.toml           # CV, early stopping, LightGBM min_child_weight, selection strategy, refit
│   ├── benchmarks.toml           # The 12 YAHPO tasks, budget, seeds, noise σ
│   ├── datasets.toml             # One section per real dataset
│   └── experiments.toml, run.toml, telemetry.toml
├── src/evosynth/
│   ├── cli.py                    # `evosynth run | scale | ablation | baselines | nas | speedup | bench | summary | compare | serve | settings | datasets`
│   ├── engine/                   # controller.py (island mode), shared.py (shared population), bandit, scoring, tiers
│   ├── optimizers/               # GA, PSO, DE, CMA-ES (ask / tell); external.py (Nevergrad baselines)
│   ├── benchmarks/               # YAHPO surrogate problems with calibrated noise
│   ├── core/ search_spaces/ datasets/ features/ models/ evaluators/ telemetry/
│   └── experiments/              # search, baselines, ablation, bench, stats (ranks, tests, ERT), summary, compare
├── results/                      # v2 runs, frozen (published on Zenodo v2.1.0); archive/ = v1
├── results_v3/                   # v3 runs: bench/, search/, summary/, ablation/, confirm/, comparison/, REPORT.md
├── tools/                        # run_experiments.py (plans), calibrate_noise.py, screen_tasks.py, make_results_v3_chapter.py, export_splits.py
├── dashboard/                    # React live telemetry dashboard (Vite + Tailwind CSS)
├── docs/                         # VitePress documentation (copied to the live site's repository)
├── handbook/                     # Project handbook (full and faculty HTML editions)
└── paper/                        # paper.tex (IEEE), report.tex, slides.tex, figures (arch.pdf, arch.drawio)
```

---

## 🚀 Quickstart

### 1. Installation

Requires Python 3.11+ (developed on 3.14).

```bash
git clone https://github.com/paarthureddy/EvoSynth.git
cd EvoSynth
python -m venv venv
venv\Scripts\activate      # Windows   (Linux/macOS: source venv/bin/activate)
pip install -e ".[all]"    # the package with every extra (NAS, baselines, tests)
```

This installs the `evosynth` command (also `python -m evosynth`). Real datasets are downloaded on first use into `.data/`, or all at once with `evosynth datasets download`.

**For the surrogate benchmark and the Nevergrad baselines**, a second environment adds YAHPO Gym and Nevergrad (yahpo-gym pins old library versions, so it is installed without its dependency pins), plus YAHPO's data:

```bash
py -3.14 -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install nevergrad==1.0.12 onnxruntime==1.32.0
.venv\Scripts\python -m pip install --no-deps yahpo-gym==1.0.2
git clone --filter=blob:none --sparse https://github.com/slds-lmu/yahpo_data.git .data/yahpo
git -C .data/yahpo sparse-checkout set rbv2_super rbv2_xgboost rbv2_ranger
```

### 2. Run

```bash
evosynth run --full --dataset adult              # one search (500 evaluations), confirmation and refit
evosynth run --full --set bandit.reward=composite_per_cost      # with the cost-aware reward
evosynth run --full --set engine.population_mode=shared         # with the shared population
evosynth baselines --test all --dataset adult    # untuned defaults, random search, Optuna, FLAML
.venv\Scripts\python -m evosynth bench --tasks super_14 --methods evosynth,de --seeds 0   # one benchmark task
evosynth summary                                 # results_v3/summary/: tables, statistics, figures
```

Every run writes to `results_v3/<experiment>/<dataset or task>/<variant>/seed_<k>/` (`manifest.json` with the exact settings, git commit and library versions; `result.json`; `run.log`). `results/` holds the published v2 runs and is frozen.

### 3. Reproduce the v3 results

```bash
.venv\Scripts\python tools/run_experiments.py v3-main                                     # 1,080 benchmark runs
.venv\Scripts\python tools/run_experiments.py v3-ablation    --results-dir results_v3/ablation
.venv\Scripts\python tools/run_experiments.py v3-confirm     --results-dir results_v3/confirm
.venv\Scripts\python tools/run_experiments.py v3-confirm-iso --results-dir results_v3/confirm
.venv\Scripts\python tools/run_experiments.py v3-real-before                              # real data (hours)
.venv\Scripts\python tools/run_experiments.py v3-real-after
evosynth summary && evosynth compare
```

### 4. Change any setting

All weights, constants and presets live in [`settings/`](settings/README.md). Edit a file, or override a value for one run:

```bash
evosynth settings show engine
evosynth run --set bandit.c=0.2 --set composite.normalisation=rank
```

### 5. Neural architecture search

The same engine searches CNN architectures on Fashion-MNIST (81.8% validation accuracy in 160 evaluations):

```bash
evosynth nas
```

### 6. Live dashboard

```bash
evosynth serve                          # terminal 1: telemetry API
cd dashboard && npm install && npm run dev   # terminal 2: open http://localhost:5173
```

---

## 📜 Documentation

The documentation is published at **[evosynth-2027.github.io/evosynth-docs](https://evosynth-2027.github.io/evosynth-docs/)** (source repository: [EVOSYNTH-2027/evosynth-docs](https://github.com/EVOSYNTH-2027/evosynth-docs)). This repository's `docs/` folder is the master copy of its pages; to browse it locally:

```bash
cd docs && npm install && npm run docs:dev
```

The project handbook in [`handbook/`](handbook/README.md) covers the problem, architecture, engine internals, experiments, results and setup in depth, and builds into a single HTML page in a full and a faculty edition.

## 🧪 Tests

```bash
pip install -e ".[all]"
python -m pytest -q          # 145 tests, under a minute (9 need YAHPO and run in the .venv)
```

---

## 📄 License & Attribution

Released under the [MIT License](LICENSE). Developed by Group G002 as an academic capstone project.
