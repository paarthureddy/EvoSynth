# Reproducing the Results

## The published data: EvoSynth-Bench

Everything behind this site's numbers is on Zenodo as **EvoSynth-Bench** (concept DOI [10.5281/zenodo.23645119](https://doi.org/10.5281/zenodo.23645119), which always points to the latest version):

| Version | DOI | Contents |
|---|---|---|
| **v3.0.0** (2 Dec 2026) | [10.5281/zenodo.24728489](https://doi.org/10.5281/zenodo.24728489) | All v3 runs (`results/v3/`): benchmark, ablations, confirmation, real data, noise calibration; every run's settings, result, trajectory, events and log; summary tables and figures; the report and the decision rules |
| v2.1.0 (27 Nov 2026) | [10.5281/zenodo.24583639](https://doi.org/10.5281/zenodo.24583639) | The v2 run on Covertype and Adult |
| v2.0.0 (26 Nov 2026) | [10.5281/zenodo.24553287](https://doi.org/10.5281/zenodo.24553287) | The exact row indices of every dataset split, the catalogue and a loader |

The datasets themselves are not redistributed: the loader fetches each from its original source and applies the published splits. Refitted final models are not included; every run can be repeated from its `manifest.json`.

## Re-running

Install both environments ([Installation](/guide/installation)), then run the experiment plans. Each plan skips runs that are already complete, so it can be stopped and restarted.

```bash
# surrogate benchmark (needs the .venv)
.venv\Scripts\python tools/run_experiments.py v3-main                                   # 1,080 runs
.venv\Scripts\python tools/run_experiments.py v3-ablation    --results-dir results_v3/ablation
.venv\Scripts\python tools/run_experiments.py v3-confirm     --results-dir results_v3/confirm
.venv\Scripts\python tools/run_experiments.py v3-confirm-iso --results-dir results_v3/confirm

# real data (hours)
.venv\Scripts\python tools/run_experiments.py v3-real-before
.venv\Scripts\python tools/run_experiments.py v3-real-after

# tables and figures
evosynth summary --results-dir results_v3
evosynth compare                                                                        # v2 against v3
```

| Plan | What | Runs |
|---|---|---|
| `v3-main` | 12 tasks × seeds 0–4 × 18 methods | 1,080 |
| `v3-ablation` | 20 + 2 one-factor changes, seeds 0–2, with their defaults | 828 |
| `v3-confirm` | Fresh seeds 5–9: default, random tier split, cost-aware, both | 240 |
| `v3-confirm-iso` | Fresh seeds 5–9: DE and PSO alone | 120 |
| `v3-real-before` | Poker Hand and HIGGS baselines | — |
| `v3-real-after` | EvoSynth variants (including one thread) and NGOpt on four datasets | — |

**Time.** One benchmark evaluation takes 1.6–3 ms, so a benchmark run takes seconds and `v3-main` under an hour on a laptop. The real-data plans take hours: an evaluation costs about 1–9 s.

## One run at a time

```bash
.venv\Scripts\python -m evosynth bench --tasks super_14 --methods evosynth,de --seeds 0
.venv\Scripts\python -m evosynth bench --methods evosynth --variant cost --set bandit.reward=composite_per_cost
evosynth run --full --dataset adult --seed 42
```

The same seed reproduces a run exactly. Each run's `manifest.json` holds the command, every resolved setting, the git commit and the package versions.

## What the tables are

| File | Contents |
|---|---|
| `summary/bench_table.md` | Per method: mean rank, mean test score, overtuning, targets, total compute, win/tie/loss and p against every EvoSynth variant |
| `summary/bench_compute.md` | Compute compared task by task: total compute and ERT, ratios, tasks, Wilcoxon with Holm |
| `summary/bench_tests.md` | Friedman, Nemenyi, gap to the per-task oracle, targets per task, definitions |
| `summary/bench_per_task.md` | Seed mean ± std per task and method |
| `summary/main_table.md` | Real data: held-out test score, latency and size per method |
| `ablation/summary/bench_ablation.md` | Every variant against its default |
| `confirm/summary/bench_compute.md` | The compute replication on seeds 5–9 |

## Citing

See [Publications and Citation](/research/publications).
