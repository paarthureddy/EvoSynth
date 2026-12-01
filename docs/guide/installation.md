# Installation

EvoSynth is a Python package with an optional React dashboard. Everything runs on a CPU.

## Requirements

| Component | Version |
|---|---|
| Python | 3.11 or newer (developed and run on 3.14, Windows) |
| Node.js | 18 or newer, only for the dashboard and this documentation site |
| Hardware | Any recent CPU. The reference machine was an 8-core / 12-thread laptop with 16 GB of RAM |
| Disk | About 230 MB for all eight datasets, 32 MB for the benchmark surrogates |

## 1. The main environment

```bash
git clone https://github.com/paarthureddy/EvoSynth.git
cd EvoSynth
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -e ".[all]"          # the package and every extra; `pip install -e .` for the core only
```

This installs the `evosynth` command. If its folder is not on `PATH`, use `python -m evosynth` (on Windows with several Pythons, `py -3.14 -m evosynth`).

### What gets installed

Dependencies are pinned in `pyproject.toml`.

| Package | Purpose | Extra |
|---|---|---|
| `ConfigSpace` | Search-space definitions and decoding of latent vectors | core |
| `numpy`, `scipy`, `pandas` | Numerics, statistics, dataset loading | core |
| `scikit-learn` | Covertype download, cross-validation, Random Forest, ExtraTrees | core |
| `xgboost`, `lightgbm` | Gradient-boosted trees | core |
| `cma` | CMA-ES | core |
| `fastapi`, `uvicorn`, `requests` | The telemetry relay and the engine's event posts | core |
| `torch`, `torchvision` | CNN architecture search | `nas` |
| `optuna`, `flaml` | Baselines | `baselines` |
| `pytest` | Tests | `dev` |

### Check the installation

```bash
evosynth settings check        # validates every file in settings/
evosynth datasets list         # the registered datasets
evosynth run                   # a short search with refit on Covertype
```

## 2. Datasets

Each dataset is downloaded on first use into `.data/` (git-ignored), or all at once:

```bash
evosynth datasets download     # about 230 MB for all eight
```

Covertype comes from scikit-learn, Fashion-MNIST from torchvision, and the others from OpenML. EvoSynth does not redistribute any data; it fixes which rows are used for search, refit and test ([Evaluation and Datasets](/concepts/evaluation)).

## 3. Benchmark environment {#benchmark-environment}

The surrogate benchmark and the Nevergrad baselines need YAHPO Gym, ONNX Runtime and Nevergrad. `yahpo-gym` pins old versions of numpy and ConfigSpace, so these packages go into a second environment that reuses the main installation (`--system-site-packages`) and adds them without their dependency pins:

```bash
py -3.14 -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install nevergrad==1.0.12 onnxruntime==1.32.0
.venv\Scripts\python -m pip install --no-deps yahpo-gym==1.0.2
```

One compatibility shim in `benchmarks/yahpo.py` makes yahpo-gym work with numpy 2 and ConfigSpace 1.x, and two in `optimizers/external.py` fix Nevergrad. You do not need to do anything for them.

YAHPO's surrogate data (only the three `rbv2` scenarios used, 32 MB) goes into `.data/yahpo`:

```bash
git clone --filter=blob:none --sparse https://github.com/slds-lmu/yahpo_data.git .data/yahpo
git -C .data/yahpo sparse-checkout set rbv2_super rbv2_xgboost rbv2_ranger
```

Run every `bench` command, the Nevergrad baseline and the v3 experiment plans with this environment:

```bash
.venv\Scripts\python -m evosynth bench --tasks super_14 --methods evosynth,de --seeds 0
```

## 4. Dashboard

```bash
cd dashboard
npm install
npm run dev                    # http://localhost:5173
```

Start `evosynth serve` before a run so the dashboard receives its events ([Dashboard](/dashboard/overview)).

## 5. This documentation site

```bash
cd docs
npm install
npm run docs:dev               # local preview
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `evosynth` is not recognised | Its scripts folder is not on `PATH`; use `python -m evosynth`. |
| `evosynth: settings error: ...` | A value in `settings/` or a `--set` override is invalid; the message names it. `evosynth settings check` validates the folder. |
| `yahpo-gym is not installed` or `No module named 'nevergrad'` | Benchmark and Nevergrad commands need the `.venv` (section 3). |
| `FrozenResultsError: results is frozen` | `results/` holds the published v2 runs and cannot be written. New runs go to `results_v3/` by default, or to `--results-dir PATH`. |
| Dashboard stays on "Waiting for engine start…" | Start `evosynth serve`; the engine re-checks every 10 s. Check that `http://localhost:8000/docs` loads. |
| `[EVAL] fold … failed` lines | A configuration could not be trained and scores 0 for that fold. Occasional failures are normal; the count is in `result.json` (`failed_folds`). |
| `budget … leaves about N Tier 2 iteration(s)` warning | Too little budget after Tier 1. Raise `budget` or lower `t1_iters` or `pop_size`. |
| Out of memory during long ablations | Lower `--max-workers` (the ablation preset uses 2). |
| Optuna or FLAML not found | `pip install -e ".[baselines]"`. |
