# EvoSynth to-do implementation plan (N1–N10 + shared population)

**Status:** plan for review, nothing implemented · **Written:** 30 November 2026 · **Baseline:** `main` (eb2466a)

**Sources:** the to-do artifact (problems P1–P12, proposals N1–N10), [repositioning-implementation-plan.md](repositioning-implementation-plan.md) (detailed work packages B1–B8, C1–C5), and the guide's decision of 30 November 2026.

**Goal.** Implement every to-do, add a shared-population variant, run the experiments, and show whether the new EvoSynth is better than the old one and than the baselines. "Better" means a win on at least one of these four measures:

| Measure | What it is | Where it is recorded |
|---|---|---|
| Accuracy | final held-out test score | `result.json → test_score` |
| Evaluations to target | evaluations needed to reach a target score (e.g. 99% of the best score any method reached on that task) | computed from `population.csv` |
| Time / compute to target | wall-clock seconds (real data) or surrogate-reported training cost (benchmarks) to reach the same target | computed from `population.csv` (`eval_seconds` / `cost` columns) |
| Final model cost | single-row prediction latency and model size | `result.json → inference` (real data only) |

**Rules that hold in every phase**

- Current behaviour stays the default. Every new behaviour is a named setting in `settings/*.toml` with a "Used in" comment, so each result change can be traced to a setting.
- `py -3.14 -m pytest` stays green, and the golden end-to-end check gives unchanged output with default settings.
- **New results go only to `results_v3/`. `results/` (the v2 smoke run that is on Zenodo v2.1.0) is never written to again.** v1 stays in `results/archive/`.
- Each phase ends with a short report to you and a commit only after you have seen the diff.

---

## Phase 0 — Separate results folder

| Step | What |
|---|---|
| 0.1 | New top-level folder `results_v3/`, with the same layout as `results/` (`<experiment>/<dataset>/<variant>/seed_<k>/`). Every new command is run with `--results-dir results_v3`, so nothing in the code's default path changes. |
| 0.2 | `tools/run_experiments.py` gets a `--results-dir` option, and new plans (`v3-pilot`, `v3-bench`, `v3-real`) that always write to `results_v3/`. Its log goes to `results_v3/runner.log`. |
| 0.3 | `evosynth summary --results-dir results_v3` writes to `results_v3/summary/`. |
| 0.4 | New command `evosynth compare --before results --after results_v3`: one before/after table per dataset (same seed, same 10,000 search rows, same budget) → `results_v3/comparison/`. |
| 0.5 | Same commit policy as now: only `result.json`, `manifest.json` and the summary/comparison files are committed; logs and `population.csv` stay local (and go to Zenodo later). |

**Done when:** a test run with `--results-dir results_v3` leaves `results/` byte-for-byte unchanged.

## Phase 1 — Feasibility (no project code changes)

| Step | What |
|---|---|
| 1.1 | Install `nevergrad`, `yahpo-gym`, `onnxruntime` into a separate `--target` folder first. If YAHPO has no Python 3.14 wheel: a Python 3.12 environment used only for benchmarks. |
| 1.2 | Download the YAHPO surrogate data to `.data/yahpo/` (git-ignored). Run one `rbv2_super` evaluation and one NGOpt ask/tell step. |
| 1.3 | Noise calibration: from the v2 `result.json` confirmation reports (2-fold search score vs 5-fold confirmed score), estimate σ of the search-score error per dataset. Surrogates are noise-free; without this noise the overtuning experiments measure nothing. |
| 1.4 | Read the abstracts of the 2026 papers the plan builds on (overtuning mitigation study, "Search More or Confirm Better?", TabPFN runtime). Notes in `plans/paper-notes.md`. |

**Done when:** both libraries run (or the fallback is chosen), and one σ per dataset is recorded.

## Phase 2 — Benchmark infrastructure (N3, N7)

| Step | What | Files |
|---|---|---|
| 2.1 | `BenchmarkProblem` interface: `space`, `evaluate`, `evaluate_config`, `test_score` (noise-free), `cost` | `src/evosynth/benchmarks/base.py` |
| 2.2 | YAHPO adapter: validation score = surrogate prediction + seeded noise (σ from 1.3); cost = the scenario's training-time target | `benchmarks/yahpo.py`, `benchmarks/registry.py` |
| 2.3 | Task suite: `rbv2_super` (model selection, closest to our `model_type` gene) + single-model `rbv2_xgboost` / `rbv2_ranger`; about 12 tasks | `benchmarks/registry.py`, `settings/benchmarks.toml` |
| 2.4 | Conditional hyperparameters: inactive genes are ignored when decoding (our own 8-D space has none, so it is unaffected) | `core/decoding.py` |
| 2.5 | `evosynth bench --tasks --methods --seeds --budget --variant`: parallel over (task, method, seed), resumable, writes `population.csv` with `test_score` and `cost` columns | `experiments/bench.py`, `cli.py` |
| 2.6 | Statistics: mean rank, win/tie/loss, Friedman + Holm-corrected Wilcoxon, critical-difference diagram, anytime curves, single-best/virtual-best gap closed, **evaluations-to-target and cost-to-target** | `experiments/stats.py`, called by `evosynth summary` |

**Tests:** conditional decoding; same seed → same noisy score; a 2-task × 2-method stub bench run; statistics match scipy on a fixed table; gap formula gives 0 at the single best and 1 at the virtual best.

## Phase 3 — Nevergrad baselines (N2, P3, P4)

| Step | What |
|---|---|
| 3.1 | `NevergradOptimizer` wrapper over the same `[0,1]^d` latent space and decoder: `NGOpt`, `TwoPointsDE`, `PSO`, `CMA` (names checked against the installed registry). Seeded from `seeding.stream`. Baselines only; not part of EvoSynth's portfolio. |
| 3.2 | Registered as `ng_ngopt`, `ng_de`, `ng_pso`, `ng_cma` in `evosynth bench`; `ng_ngopt` also added to `evosynth baselines` for the real case study. |

**Tests:** deterministic under a fixed seed; respects the budget; runs on the 8-D space and on one YAHPO space.

## Phase 4 — Controller changes

All four are settings; defaults reproduce the current behaviour.

### 4.1 Rank-normalised composite (N5, P5)
`[composite] normalisation = "minmax" | "rank"` in `settings/engine.toml`. In `rank` mode each metric is `(rank − 1)/(n_islands − 1)` (average ranks for ties), then the same weights and UCB1. It replaces min-max; the two are never summed. File: `engine/scoring.py`.

### 4.2 Cost-aware reward (resources/time)
`[bandit] reward = "composite" | "composite_per_cost"`. Each arm's composite is divided by its normalised mean evaluation cost since the last scoring call (measured seconds on real data, `problem.cost` on surrogates). Files: `engine/controller.py`, `engine/bandit.py`.

### 4.3 Selection strategies and overtuning measurement (N6, P6)
`[selection] strategy = "raw" | "confirm_topk" (default) | "confirm_in_budget"` (+ one mitigation from the 2026 study, chosen in 1.4). Every run records the raw-best configuration's test score next to the selected one (`selection.raw_best_test_score`; one extra refit on real data, free on surrogates). Overtuning metric per run, using the 2025 best-paper definition. File: `experiments/selection.py`.

### 4.4 Shared-population variant (faculty objections 2 and 3)
`[engine] population_mode = "islands" (default) | "shared"`. New `engine/shared.py`, `SharedPopulationController`, AMALGAM-style:

1. One population of N individuals (N = the current total population, 40).
2. Each generation, the UCB1 bandit splits the N offspring among GA, PSO, DE and CMA-ES (each algorithm gets at least a minimum share).
3. Every algorithm creates its offspring **from the same shared population**:
   - GA: tournament selection, crossover and mutation from the shared population.
   - DE: rand/1/bin with donors drawn from the shared population.
   - PSO: each individual keeps a velocity and personal best; the global best is the population best.
   - CMA-ES: mean and covariance updated from the best μ of the shared population, then sampled.
4. Offspring and parents are merged and the best N survive ((μ+λ) selection).
5. Credit: each algorithm's reward is the share of its offspring that survived, plus its improvement of the best score (fed to the same UCB1, and optionally to the rank/cost options above).
6. Same budget, the same selection step, and the same `population.csv` logging as the island model, so the two can be compared directly.

Tests: deterministic under a seed; respects the budget; offspring shares sum to N; all four algorithms read the same population object.

## Phase 5 — Pilot and checkpoint

Run `evosynth bench` on 5 tasks × 3 seeds × {EvoSynth islands, EvoSynth shared, EvoSynth rank, EvoSynth cost-aware, each EA alone, NGOpt, random, Optuna TPE}, 500 evaluations, into `results_v3/bench_pilot/`. Report: on which of the four measures each EvoSynth variant wins, ties or loses.

**Checkpoint with you:** choose which variants go into the full study, and whether any becomes the new default.

## Phase 6 — Full experiments (all into `results_v3/`)

| Step | What | Size / compute (estimate) |
|---|---|---|
| 6.1 Main surrogate study | every method on the full suite; selection `raw` / `confirm_topk` / `confirm_in_budget` for EvoSynth and one baseline | about 12 tasks × 5 seeds × about 12 methods × 500 evaluations; hours |
| 6.2 Ablations (N8) | min-max vs rank; composite vs per-cost; each weight ±50%; c ∈ {0.03, 0.1, 0.3, 1.0}; swap margin ∈ {0.05, 0.10, 0.20}; tier split stratified/random/elite; islands vs shared; our GA/PSO/DE vs Nevergrad's | 12 tasks × 3–5 seeds per setting; hours |
| 6.3 Real case study (N9) | Covertype, Adult, Poker Hand and HIGGS; seed 42, 10,000 search rows, 500 evaluations (same as v2): new EvoSynth default, shared variant, NGOpt, EvoSynth without the FE gene, raw-best vs confirmed refit, inference cost. Poker Hand and HIGGS have no v2 run, so they also get the v2-equivalent runs (EvoSynth with default settings, Random Search, Optuna TPE, untuned defaults, FLAML) as their "before" side | about 4–5 h per dataset (Poker Hand less); can run overnight |
| 6.4 Own-space surrogate (N4), optional | surrogate trained on our logged real evaluations; used only if Spearman ≥ 0.8 on held-out rows | first to drop if time is short |
| 6.5 NAS (N10) | no new runs; keep the v2 run as a one-paragraph demo | none |

## Phase 7 — Results and before/after comparison

| Output | Where |
|---|---|
| Summary tables, CD diagrams, anytime curves, gap closed, evaluations/cost to target | `results_v3/summary/` |
| Before/after: v2 smoke vs v3 on Covertype and Adult (test score, CV score, evaluations to target, search time, inference latency and size) | `results_v3/comparison/` |
| A short results report for the guide: where EvoSynth wins, ties or loses on each of the four measures | `results_v3/REPORT.md` (and an artifact page if you want one) |

## Phase 8 — Paper 1 (after the guide sees Phase 7)

Paper, report, slides, handbook, README, docs, and a new Zenodo version, following the existing citation policy. Framing (N1) is decided after the results, not before.

---

## Problem statement 2 (paper 2) — separate plan later

Low-rank evolved adapters for curriculum transfer (confirmed by the guide). It gets its own phase-wise plan when you ask for it. It will start with getting the Nisioti et al. (2025) code running and reproducing one of their baselines.

## Decisions for you

1. **Folder name:** `results_v3/` (v1 = archive, v2 = current `results/`). OK, or another name?
2. **Branch:** work on a new branch `todos` so `main` stays as submitted until the results are in, or directly on `main` as before?
3. **Real case study seeds:** seed 42 only (directly comparable with v2, about 8 h), or seeds 42–44 (about 24 h)?
