# Settings Reference

Every setting in the `settings/` folder, generated from the comments in the files by `tools/make_settings_reference.py`. How values are chosen and overridden is explained in [Configuration](/guide/configuration). Override any of them for one run with `--set section.key=value`.

Files:

- [`run.toml`](#run)
- [`engine.toml`](#engine)
- [`optimizers.toml`](#optimizers)
- [`search_spaces.toml`](#search-spaces)
- [`evaluation.toml`](#evaluation)
- [`datasets.toml`](#datasets)
- [`benchmarks.toml`](#benchmarks)
- [`experiments.toml`](#experiments)
- [`telemetry.toml`](#telemetry)

## `run.toml` {#run}

### `[run]`

| Setting | Default | Description | Range |
|---|---|---|---|
| `seed` | `42` | Search seed: ALL randomness of the search itself. Change it (or use --seed / --seeds) to repeat a run with different randomness; the same seed always reproduces the same run. Each component gets its own generator derived from this seed + its name (src/evosynth/seeding.py → stream), so components never disturb each other's random numbers. | any integer &gt;= 0 |
| `data_seed` | `42` | Data seed: how the data is split — search subsample, CV folds, refit train/test split, NAS validation split. Kept fixed across seeds so every run of every method uses the same data. | any integer &gt;= 0 |
| `max_workers` | `0` | Parallel evaluation threads. 0 = automatic = min(8, CPU count). | 0 (auto) or 1–64 |

## `engine.toml` {#engine}

### `[engine]`

DynamicOptimizer defaults, read in src/evosynth/engine/controller.py → DynamicOptimizer.__init__ whenever the corresponding argument is None. The [experiments.*] presets below override budget / pop_size / t1_iters / k_iters for each kind of run.

| Setting | Default | Description | Range |
|---|---|---|---|
| `budget` | `2000` | Total number of model evaluations for one run (shared by all four optimizers). | ≥ pop_size + 4·t1_iters·(island size); typically 120–2500 |
| `pop_size` | `100` | Size N of the initial random population. | ≥ 40 with t1_fraction 0.40 (each Tier 1 island needs ≥ min_island_size members) |
| `t1_iters` | `30` | Number of Tier 1 tournament iterations before the top optimizers are promoted. | ≥ 1; typically 3–30 |
| `k_iters` | `10` | Checkpoint interval k: every k iterations scoring, SWAP, stagnation injection and elite sharing are evaluated. Also sets the cooldown (= cooldown_multiplier · k). With auto_k = true this is an upper bound: k is lowered so Tier 2 reaches min_t2_checkpoints. | ≥ 1 |
| `auto_k` | `true` | Size k automatically so Tier 2 reaches at least min_t2_checkpoints checkpoints (estimated from budget, pop_size, t1_iters and the island size). | true / false;  min_t2_checkpoints ≥ 1 |
| `min_t2_checkpoints` | `2` | See `auto_k` above. |  |
| `t1_fraction` | `0.40` | Fraction of the initial population that seeds Tier 1 (4 islands); the rest is the Tier 2 reserve. Island size = int(pop_size · t1_fraction) // 4. | 0.1–0.9 |
| `min_island_size` | `4` | Minimum members per Tier 1 island: below 4, diversity and selection are degenerate. | ≥ 2; default 4 |
| `tier_split` | `"stratified"` | How the initial population is divided into Tier 1 islands and the Tier 2 reserve: "stratified" every island / reserve group gets one random member from each fitness-rank stratum "random" uniform random shuffle "elite" v1 behaviour: best t1_fraction to Tier 1 in rank slices (GA gets the best) | "stratified" \| "random" \| "elite" |
| `population_mode` | `"islands"` | Population model. "islands" the two-tier island model (Tier 1 competition, promotion, Tier 2, SWAP; original) "shared" one population shared by GA, PSO, DE and CMA-ES (AMALGAM-style): every generation the bandit splits the offspring among them, all four breed from the same population, the best pop_size of parents + offspring survive, and credit = share of an algorithm's offspring that survived. See src/evosynth/engine/shared.py and [shared] below. | "islands", "shared" |
| `n_promoted` | `2` | How many Tier 1 optimizers are promoted to Tier 2 after the tournament. | 2 (fixed until the tier logic is generalised) |

### `[shared]`

Shared-population mode only ([engine] population_mode = "shared"; src/evosynth/engine/shared.py).

| Setting | Default | Description | Range |
|---|---|---|---|
| `min_share` | `0.1` | Minimum share of each generation's offspring every algorithm gets (so none is starved and its credit stays measurable). 4 algorithms × 0.1 = 40% fixed, 60% allocated by the bandit. |  |
| `reward_memory` | `0.5` | Memory of the reward (exponentially weighted mean of an algorithm's survival rates): reward = memory · reward + (1 − memory) · this generation's survival rate. 0 = last generation only. |  |

### `[bandit]`

UCB1 bandit over the optimizer families; it makes the promotion and SWAP decisions:

| Setting | Default | Description | Range |
|---|---|---|---|
| `c` | `0.1` | Exploration constant c. | 0.0 (no exploration) – 2.0; typical 0.05–0.5 |
| `reward` | `"composite"` | Bandit reward. "composite" the composite score (original behaviour) "composite_per_cost" composite / relative cost per evaluation of the island since the last scoring call (its mean cost / the mean over the islands scored, clipped to [0.25, 4]): families whose evaluations are cheaper (e.g. smaller models) are favoured at equal composite. Cost = the evaluator's reported cost (surrogates: predicted training seconds), else measured seconds. | "composite", "composite_per_cost" |

### `[composite]`

Composite score = Σ weight · (normalised metric across the islands being compared; min-max by default, ranks with normalisation = "rank"). The five weights must sum to 1.0.

| Setting | Default | Description | Range |
|---|---|---|---|
| `fitness` | `0.30` | Weight of the island's best fitness (accuracy). | 0–1 |
| `speed` | `0.25` | Weight of speed: improvement of the family's best since its last scoring call. | 0–1 |
| `efficiency` | `0.15` | Weight of efficiency: that improvement per second of evaluation time spent on the family. | 0–1 |
| `diversity` | `0.15` | Weight of diversity: mean pairwise latent distance between island members / sqrt(d). | 0–1 |
| `trend` | `0.15` | Weight of trend: slope of the family's best over its last trend_window scoring calls. | 0–1 |
| `trend_window` | `3` | Number of scoring calls the trend slope is fitted over. | ≥ 2 |
| `normalisation` | `"minmax"` | How each metric is normalised across the islands scored together. "minmax" (value − min) / (max − min) the original behaviour "rank" (rank − 1) / (n_islands − 1), average ranks for ties: robust to one island's outlier jump (the "Ranking Trick", AutoML 2025). Replaces min-max; never summed with it. | "minmax", "rank" |
| `tie_value` | `0.5` | Value given to a metric when every island has the same value (no spread to normalise). | 0–1 |

### `[safeguards]`

SWAP / grace period / rollback / cooldown / stagnation injection / elite sharing. unless stated otherwise.

| Setting | Default | Description | Range |
|---|---|---|---|
| `swap_margin` | `0.10` | Additive UCB margin: SWAP happens when UCB(best Tier 1) &gt; UCB(worst Tier 2) + swap_margin. The rule is additive (a difference of UCB scores), not a percentage. | 0.0–0.5 |
| `grace_iters` | `5` | Iterations a newly swapped-in optimizer has to improve the global best before rollback. | ≥ 1 |
| `cooldown_multiplier` | `2` | Cooldown after a SWAP (demoted optimizer) or rollback (failed challenger) = multiplier · k_iters. | ≥ 0 |
| `stagnation_limit` | `3` | Consecutive checkpoints without improvement before a Tier 2 island gets random injection. | ≥ 1 |
| `t1_inject_pct` | `0.50` | Fraction of a stagnant Tier 1 island replaced by fresh random vectors (at any checkpoint without improvement). | 0–1 |
| `t2_inject_pct` | `0.20` | Fraction of a stagnant Tier 2 island replaced by fresh random vectors. | 0–1 |
| `elite_pct` | `0.20` | Fraction of each Tier 2 island exchanged at every checkpoint (pairwise elite sharing). | 0–0.5 |

## `optimizers.toml` {#optimizers}

### `[optimizers.ga]`

Genetic Algorithm — src/evosynth/optimizers/ga.py

| Setting | Default | Description | Range |
|---|---|---|---|
| `mutation_rate` | `0.1` | Per-gene probability of Gaussian mutation. | 0–1 |
| `mutation_sigma` | `0.1` | Standard deviation of the Gaussian mutation noise (latent units). | 0.01–0.5 |
| `tournament_size` | `2` | Number of random candidates per parent tournament. | ≥ 1 |

### `[optimizers.pso]`

Particle Swarm Optimization — src/evosynth/optimizers/pso.py

| Setting | Default | Description | Range |
|---|---|---|---|
| `w` | `0.5` | Inertia weight w. |  |
| `c1` | `1.5` | Cognitive coefficient c1 (pull to personal best). |  |
| `c2` | `1.5` | Social coefficient c2 (pull to global best). |  |
| `init_velocity` | `0.1` | Initial velocities are drawn from U(−init_velocity, +init_velocity). |  |

### `[optimizers.de]`

Differential Evolution (DE/rand/1/bin, one-to-one selection: a trial replaces only its own target)

| Setting | Default | Description | Range |
|---|---|---|---|
| `F` | `0.8` | Mutation (differential weight) F: donor = a + F·(b − c). |  |
| `CR` | `0.7` | Binomial crossover rate CR. |  |

### `[optimizers.cmaes]`

CMA-ES (wraps the `cma` library) — src/evosynth/optimizers/cmaes.py

| Setting | Default | Description | Range |
|---|---|---|---|
| `sigma0` | `0.25` | Initial step size σ0 in latent units. |  |
| `min_popsize` | `4` | Minimum CMA population per generation (popsize = max(min_popsize, island size)). |  |
| `default_mean` | `0.5` | Start mean used when the optimizer has no seed population (every latent coordinate). |  |

### `[optimizers.nevergrad]`

Nevergrad baselines (NGOpt, TwoPointsDE, PSO, CMA) — src/evosynth/optimizers/external.py

| Setting | Default | Description | Range |
|---|---|---|---|
| `parametrization` | `"typed"` | How Nevergrad sees the search space. typed: one Nevergrad parameter per hyperparameter with its real type (Choice for categoricals, Log for log-scale ranges, integer casting for integers), so NGOpt chooses its algorithm from the true variable types; every value is encoded back to the same [0,1] latent vector with ConfigSpace's to_vector, so evaluator and decoder are unchanged. array: a plain bounded array in [0,1]^d, exactly EvoSynth's view (thepilot setting). |  |

## `search_spaces.toml` {#search-spaces}

### `[search_space.tabular]`

The 8-dimensional tabular search space (model family + FE strategy + 6 hyperparameters). XGBoost always uses the gbtree booster: the 'booster' gene (gbtree / dart) was removed because Ranges are {low, high} (inclusive); log = true means log-uniform scaling; int = true makes it an integer hyperparameter (otherwise it is a float).

| Setting | Default | Description | Range |
|---|---|---|---|
| `model_types` | `["XGBoost", "RandomForest", "LightGBM", "ExtraTrees"]` | Categorical, order = latent bins |  |
| `fe_strategies` | `["none", "stats", "interactions"]` | Categorical (see [features]) |  |
| `learning_rate` | `{ low = 0.01, high = 0.3, log = true }` | XGBoost / LightGBM |  |
| `n_estimators` | `{ low = 50,   high = 500, int = true }` | All models |  |
| `max_depth` | `{ low = 3,    high = 10, int = true }` | All models |  |
| `subsample` | `{ low = 0.5,  high = 1.0 }` | XGBoost / LightGBM |  |
| `colsample_bytree` | `{ low = 0.3,  high = 1.0 }` | XGB/LGBM; max_features for RF/ET |  |
| `reg_alpha` | `{ low = 0.0,  high = 10.0 }` | XGBoost / LightGBM (L1) |  |

### `[search_space.nas]`

CNN architecture search space.

| Setting | Default | Description | Range |
|---|---|---|---|
| `conv1_channels` | `[16, 32, 64]` |  |  |
| `conv2_channels` | `[32, 64, 128]` | See `conv1_channels` above. |  |
| `fc_units` | `[64, 128, 256]` | See `conv2_channels` above. |  |
| `optimizers` | `["Adam", "SGD", "RMSprop"]` | See `fc_units` above. |  |
| `activations` | `["relu", "leaky_relu"]` | See `optimizers` above. |  |
| `dropout_rate` | `{ low = 0.0,    high = 0.5 }` | See `activations` above. |  |
| `learning_rate` | `{ low = 0.0001, high = 0.1, log = true }` | See `dropout_rate` above. |  |

### `[search_space.toy]`

4-D test space for the DummyObjectiveFunction (unit tests only; no dataset).

| Setting | Default | Description | Range |
|---|---|---|---|
| `learning_rate` | `{ low = 0.001, high = 0.3, log = true }` |  |  |
| `num_layers` | `{ low = 1,     high = 10, int = true }` | See `learning_rate` above. |  |
| `optimizers` | `["Adam", "SGD", "RMSprop"]` | See `num_layers` above. |  |
| `dropout` | `{ low = 0.0,   high = 0.5 }` | See `optimizers` above. |  |

## `evaluation.toml` {#evaluation}

### `[evaluation]`

How a candidate configuration is scored during search (tabular).

| Setting | Default | Description | Range |
|---|---|---|---|
| `cv_folds` | `2` | Cross-validation folds (StratifiedKFold, shuffled, run.data_seed). |  |
| `early_stopping` | `true` | Early stopping for XGBoost / LightGBM, in the search AND in the refit. Off: they train all n_estimators rounds on the whole training fold (used by `evosynth speedup`). | true / false |
| `early_stopping_rounds` | `10` | Boosted models stop after this many rounds without improvement on the early-stopping set. | 5–50 |
| `early_stopping_fraction` | `0.15` | Share of each TRAINING fold held back as the early-stopping set for XGBoost / LightGBM. RandomForest / ExtraTrees train on the whole training fold. | 0.05–0.5 |
| `lgbm_min_child_weight` | `0.1` | LightGBM minimum sum of hessians in a leaf (min_child_weight), in the search AND the refit. 0.1 (was LightGBM's default 1e-3): with ultra-rare classes (Poker Hand: 1 and 14 training rows) the default lets multiclass leaves take extreme values, the validation loss rises for 100+ rounds and early stopping halts at 12-35 trees, so the test score of near-identical configurations ranged from 69 to 99 (diagnosed 2026-12-01; with 0.1 every LightGBM configuration got 99.2-99.3). |  |
| `search_tree_cap` | `150` | RandomForest / ExtraTrees are capped at this many trees during search (n_estimators = min(n, cap)). |  |
| `bagging_depth_multiplier` | `3` | RF/ET depth = max_depth × multiplier, or unlimited when max_depth is at its upper bound. | ≥ 1 |
| `failed_fold_score` | `0.0` | Score recorded for a CV fold whose model raised an exception (fraction of the metric). 0.0 (was 0.5), and every failure is printed and counted (TabularEvaluator.failed_folds). | 0–1 |
| `model_n_jobs` | `1` | Threads per individual model during search (parallelism comes from max_workers instead). | 1 |

### `[selection]`

Confirm before select: the search's best CV score is the maximum of many noisy cv_folds-fold estimates, so it is biased upwards. After the search, the top_k distinct configurations (by search score) are re-scored with confirm_folds-fold CV on the same search rows, and the best confirmed one is refitted. These extra fits are not counted in the evaluation budget; result.json records them under "confirmation".

| Setting | Default | Description | Range |
|---|---|---|---|
| `enabled` | `true` |  |  |
| `top_k` | `5` | See `enabled` above. | ≥ 1 |
| `confirm_folds` | `5` | See `top_k` above. | 2–10 |
| `strategy` | `"confirm_topk"` | Selection strategy. enabled = false is the same as "raw". "raw" select the best search score (no confirmation) "confirm_topk" confirmation as above, its fits not counted in the budget (default) "confirm_in_budget" the same confirmation, with its fits taken from the search budget: the search gets budget − ceil(top_k · confirm_folds / evaluation.cv_folds) evaluations | "raw", "confirm_topk", "confirm_in_budget" |
| `refit_raw_best` | `true` | Also refit the configuration with the best raw search score and record its held-out test score next to the selected one (result.json → selection.raw_best_test_score), so every run shows whether confirming helped. One extra refit when the two differ (real data); free on benchmarks. | true / false |

### `[features]`

Dataset-agnostic feature engineering (`fe_strategy` gene).

| Setting | Default | Description | Range |
|---|---|---|---|
| `continuous_unique_threshold` | `15` | A column counts as continuous if it has more unique values than this (in the sample below). |  |
| `detection_sample_rows` | `2000` | Number of leading rows inspected to detect continuous columns. |  |
| `max_interaction_features` | `6` | 'interactions' uses the top-N continuous columns by variance (N·(N−1)/2 pairs × 2 features). | 2–15 |

### `[refit]`

Post-search generalisation refit of the selected configuration (held-out test). The SAME refit is used for every tuned method: EvoSynth, Random Search and Optuna. Train / test rows are set per dataset (refit_train_rows, test_rows in settings/datasets.toml).

| Setting | Default | Description | Range |
|---|---|---|---|
| `min_trees_bagging` | `150` | Train / test rows are set per dataset (refit_train_rows, test_rows in settings/datasets.toml). Minimum trees in the refit model: n_estimators = max(tuned value, minimum). RandomForest / ExtraTrees |  |
| `min_trees_lgbm` | `250` | LightGBM |  |
| `min_trees_xgb` | `200` | XGBoost |  |
| `model_n_jobs` | `-1` | Threads per model at refit time (-1 = all cores). |  |

### `[inference]`

Measured inference cost of every refitted model, stored in result.json "inference".

| Setting | Default | Description | Range |
|---|---|---|---|
| `single_row_repeats` | `200` | One-row predictions timed (median and 95th percentile reported). | ≥ 10 |

## `datasets.toml` {#datasets}

### `[datasets.covertype]`

UCI Forest Covertype — 581,012 rows × 54 numeric features, 7 classes (primary benchmark).

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"sklearn.fetch_covtype"` | See `kind` above. |  |
| `display_name` | `"UCI Forest Covertype (581,012 samples, 54 features, 7 classes)"` | See `source` above. |  |
| `metric` | `"accuracy"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"mlogloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.higgs]`

HIGGS (OpenML 23512, the 98,050-row version) — 28 numeric physics features, binary, 53/47 classes. 1 row has missing values (median-filled).

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `23512` | See `source` above. |  |
| `display_name` | `"HIGGS, OpenML 23512 (98,050 samples, 28 features, 2 classes)"` | See `openml_id` above. |  |
| `metric` | `"roc_auc"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"logloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.adult]`

Adult / Census Income (OpenML 1590) — 48,842 rows × 14 features (8 categorical), binary,

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `1590` | See `source` above. |  |
| `display_name` | `"Adult (Census Income), OpenML 1590 (48,842 samples, 14 features, 2 classes)"` | See `openml_id` above. |  |
| `metric` | `"roc_auc"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"logloss"` | See `metric` above. |  |
| `test_rows` | `12000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `36000` | See `search_subsample` above. |  |

### `[datasets.airlines]`

Airlines delay (OpenML 1169) — 539,383 rows × 7 features (4 categorical: airline, airports, day of week), binary, 55/45 classes. Large and noisy.

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `1169` | See `source` above. |  |
| `display_name` | `"Airlines delay, OpenML 1169 (539,383 samples, 7 features, 2 classes)"` | See `openml_id` above. |  |
| `metric` | `"roc_auc"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"logloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.poker_hand]`

Poker Hand (OpenML 1569, v2) — 1,025,000 rows × 10 features, 9 classes (heavily imbalanced: the two largest classes hold 92%; the smallest has 17 rows). v2 is used because v1 has a class of 8 rows. Card interactions decide the class.

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `1569` | See `source` above. |  |
| `display_name` | `"Poker Hand, OpenML 1569 (1,025,000 samples, 10 features, 9 classes)"` | See `openml_id` above. |  |
| `metric` | `"accuracy"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"mlogloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.miniboone]`

MiniBooNE particle identification (OpenML 41150) — 130,064 rows × 50 numeric features, binary, 72/28 classes.

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `41150` | See `source` above. |  |
| `display_name` | `"MiniBooNE, OpenML 41150 (130,064 samples, 50 features, 2 classes)"` | See `openml_id` above. |  |
| `metric` | `"roc_auc"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"logloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.jannis]`

Jannis (OpenML 41168, AutoML benchmark) — 83,733 rows × 54 numeric features, 4 classes (46% majority).

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"tabular"` |  |  |
| `source` | `"openml"` | See `kind` above. |  |
| `openml_id` | `41168` | See `source` above. |  |
| `display_name` | `"Jannis, OpenML 41168 (83,733 samples, 54 features, 4 classes)"` | See `openml_id` above. |  |
| `metric` | `"accuracy"` | See `display_name` above. |  |
| `xgb_eval_metric` | `"mlogloss"` | See `metric` above. |  |
| `test_rows` | `20000` | See `xgb_eval_metric` above. |  |
| `search_subsample` | `20000` | See `test_rows` above. |  |
| `refit_train_rows` | `60000` | See `search_subsample` above. |  |

### `[datasets.fashion_mnist]`

Fashion-MNIST — 70,000 grayscale 28×28 images, 10 balanced classes (NAS). The official 10,000-image test set is held out; the search trains on search_train_rows and validates on search_val_rows, both stratified samples of the 60,000 training images.

| Setting | Default | Description | Range |
|---|---|---|---|
| `kind` | `"image"` |  |  |
| `source` | `"torchvision.FashionMNIST"` | See `kind` above. |  |
| `display_name` | `"Fashion-MNIST (70,000 images, 28×28 grayscale, 10 classes)"` | See `source` above. |  |
| `metric` | `"accuracy"` | See `display_name` above. |  |
| `search_train_rows` | `10000` | See `metric` above. |  |
| `search_val_rows` | `2500` | See `search_train_rows` above. |  |

## `benchmarks.toml` {#benchmarks}

### `[benchmarks]`

Surrogate HPO benchmarks: each evaluation is a prediction of a model trained on precomputed results (YAHPO Gym, rbv2 scenarios, about 2 ms), not a training job.

| Setting | Default | Description | Range |
|---|---|---|---|
| `yahpo_data_dir` | `".data/yahpo"` | Folder with the YAHPO surrogate data (sparse clone of github.com/slds-lmu/yahpo_data: rbv2_super, rbv2_xgboost, rbv2_ranger), relative to the project root. |  |
| `budget` | `500` | Evaluations per run (all methods get the same budget). |  |
| `seeds` | `[0, 1, 2, 3, 4]` | Seeds run per (task, method) when `evosynth bench` is given no --seeds. |  |
| `workers` | `0` | Parallel worker processes (one run per process at a time). 0 = CPU count − 1. |  |
| `metric` | `"acc"` | Performance target reported by YAHPO for every task (scores are target × 100, maximised). |  |
| `trainsize` | `1.0` | Fidelity used for every evaluation: the full training set and YAHPO's 10 resampling repeats. |  |
| `repl` | `10` | See `trainsize` above. |  |

### `[benchmarks.noise]`

Surrogates are noise-free. To let selection under noise (overtuning) happen, the validation score a method sees is the surrogate prediction plus Gaussian noise; the noise-free prediction is the "test" score. The noise of one configuration is fixed for a run (seeded by run seed, task and the decoded configuration), like the fixed fold split of a real search. Calibrated on real data: standard deviation of the 2-fold search score across fold splits, 10,000 search rows:

| Setting | Default | Description | Range |
|---|---|---|---|
| `sigma` | `0.36` | Score points (% accuracy) for a cv_folds-fold search evaluation k-fold confirmation (confirm-before-select) re-draws the noise with sigma · sqrt(search_folds / k): more folds, less noise. search_folds = the real search's [evaluation] cv_folds (2). | ≥ 0 |
| `search_folds` | `2` | See `sigma` above. | ≥ 2 |

### `[benchmarks.tasks]`

Drawn per scenario s (super 0, xgboost 1, ranger 2) with numpy default_rng(s).choice(sorted ids, n, replace=False), ids already drawn excluded. Screened for saturation (tools/screen_tasks.py, results_v3/calibration/task_screen.json): a task is dropped if &gt;= 1 % of 5000 random configurations score within 0.1 points of the sample's best (Random Search would then solve it). Dropped: xgboost_1493 (3.6 %); replacement drawn with default_rng(100 + s).permutation(the remaining sorted ids): xgboost_40982. rbv2_super chooses among 6 learners (39-D space with conditional hyperparameters, like EvoSynth's model_type gene); rbv2_xgboost (15-D) and rbv2_ranger (9-D) tune one learner.

| Setting | Default | Description | Range |
|---|---|---|---|
| `super_14` | `["rbv2_super", "14"]` |  |  |
| `super_300` | `["rbv2_super", "300"]` | See `super_14` above. |  |
| `super_375` | `["rbv2_super", "375"]` | See `super_300` above. |  |
| `super_1475` | `["rbv2_super", "1475"]` | See `super_375` above. |  |
| `super_1501` | `["rbv2_super", "1501"]` | See `super_1475` above. |  |
| `super_40975` | `["rbv2_super", "40975"]` | See `super_1501` above. |  |
| `xgboost_1480` | `["rbv2_xgboost", "1480"]` | See `super_40975` above. |  |
| `xgboost_40978` | `["rbv2_xgboost", "40978"]` | See `xgboost_1480` above. |  |
| `xgboost_40982` | `["rbv2_xgboost", "40982"]` | See `xgboost_40978` above. |  |
| `ranger_31` | `["rbv2_ranger", "31"]` | See `xgboost_40982` above. |  |
| `ranger_334` | `["rbv2_ranger", "334"]` | See `ranger_31` above. |  |
| `ranger_41027` | `["rbv2_ranger", "41027"]` | See `ranger_334` above. |  |

## `experiments.toml` {#experiments}

### `[experiments.search_demo]`

Quick search + refit. Command: `evosynth run` (default preset).

| Setting | Default | Description | Range |
|---|---|---|---|
| `budget` | `200` |  |  |
| `pop_size` | `40` | See `budget` above. |  |
| `t1_iters` | `3` | See `pop_size` above. |  |
| `k_iters` | `2` | See `t1_iters` above. |  |

### `[experiments.search_full]`

Command: `evosynth run --full` (or --preset search_full). Applied exactly like search_demo.

| Setting | Default | Description | Range |
|---|---|---|---|
| `budget` | `500` |  |  |
| `pop_size` | `40` | See `budget` above. |  |
| `t1_iters` | `5` | See `pop_size` above. |  |
| `k_iters` | `3` | See `t1_iters` above. |  |

### `[experiments.scaling]`

Budget-scaling runs with checkpointing. Command: `evosynth scale --budget N`. t1_iters = max(t1_iters_min, int(t1_iters_fraction · budget)); k_iters likewise.

| Setting | Default | Description | Range |
|---|---|---|---|
| `budgets` | `[300, 500, 1000]` | Allowed `evosynth scale --budget` values (120 removed: no Tier 2 at pop 40) |  |
| `default_budget` | `500` | See `budgets` above. |  |
| `pop_size` | `40` | See `default_budget` above. |  |
| `t1_iters_fraction` | `0.03` | See `pop_size` above. |  |
| `t1_iters_min` | `3` | See `t1_iters_fraction` above. |  |
| `k_iters_fraction` | `0.02` | See `t1_iters_min` above. |  |
| `k_iters_min` | `2` | See `k_iters_fraction` above. |  |
| `checkpoint_interval` | `10` | Write checkpoint JSON every N evaluations (run_benchmark → monitored_evaluate) |  |

### `[experiments.ablation]`

Isolated optimizers vs EvoSynth. Command: `evosynth ablation --setup NAME [--splits ...]`.

| Setting | Default | Description | Range |
|---|---|---|---|
| `setups` | `{ "CVGS-500" = 500, "CVGS-1000" = 1000 }` | Setup name → budget (run_ablation) |  |
| `pop_size` | `40` | Run_ablation (--pop-size default) |  |
| `max_workers` | `2` | Run_ablation (--max-workers default; low to limit RAM) |  |
| `checkpoint_interval` | `10` | Run_isolated_optimizer (resume state saved every N evals) |  |
| `share_checkpoint_fraction` | `0.25` | Run_ablation: comparison mark = int(budget · fraction) ("25% budget share") |  |
| `passive_marks` | `10` | Run_benchmark_setup: isolated runs scored together at budget·i/10 (+ the mark) |  |
| `evosynth_splits` | `["stratified"]` | Run_benchmark_setup: one EvoSynth run per tier split (--splits overrides; "stratified,random,elite" = the split ablation of) |  |
| `batch_min` | `5` | Run_isolated_optimizer: batch = max(batch_min, min(batch_max, pop // batch_divisor)) |  |
| `batch_max` | `10` | See `batch_min` above. |  |
| `batch_divisor` | `3` | See `batch_max` above. |  |
| `t1_iters_fraction` | `0.03` | Run_benchmark_setup: EvoSynth t1_iters = max(3, int(0.03 · budget)) (Tier 2 gets ~5 / ~13 iterations at pop 40) |  |
| `t1_iters_min` | `3` | See `t1_iters_fraction` above. |  |
| `k_iters_fraction` | `0.02` | Run_benchmark_setup: EvoSynth k_iters = max(2, int(0.02 · budget)) |  |
| `k_iters_min` | `2` | See `k_iters_fraction` above. |  |

### `[experiments.baselines]`

Competitor and floor baselines. Command: `evosynth baselines --test ...`.

| Setting | Default | Description | Range |
|---|---|---|---|
| `default_models` | `["XGBoost", "LightGBM", "RandomForest", "ExtraTrees"]` | Run_defaults (untuned floors) |  |
| `random_search_trials` | `120` | Run_random_search (--trials overrides) |  |
| `optuna_trials` | `120` | Run_optuna_baseline (--trials overrides) |  |
| `flaml_time_budget` | `585` | Seconds; run_flaml_baseline (--time-budget overrides) |  |
| `flaml_estimators` | `["lgbm", "rf", "extra_tree", "xgboost"]` | Run_flaml_baseline |  |

### `[experiments.nas]`

CNN architecture search. epochs / batch_size / sgd_momentum / device are read by

| Setting | Default | Description | Range |
|---|---|---|---|
| `budget` | `160` |  |  |
| `pop_size` | `40` | See `budget` above. |  |
| `t1_iters` | `3` | See `pop_size` above. |  |
| `k_iters` | `2` | See `t1_iters` above. |  |
| `epochs` | `2` | ImageCNNEvaluator.__init__ default |  |
| `batch_size` | `64` | ImageCNNEvaluator.__init__ |  |
| `dataset` | `"fashion_mnist"` | [datasets.&lt;name&gt;] of kind "image": run_nas, ImageCNNEvaluator.__init__ |  |
| `sgd_momentum` | `0.9` | ImageCNNEvaluator.evaluate (when optimizer = SGD) |  |
| `device` | `"cpu"` | ImageCNNEvaluator.__init__ ("cuda" used only if available) |  |

### `[experiments.speedup]`

Parallel-workers + early-stopping speed-up benchmark. Command: `evosynth speedup`.

| Setting | Default | Description | Range |
|---|---|---|---|
| `configurations` | `40` | Random configurations evaluated under each condition (one population). | ≥ 4 |
| `workers` | `0` | Parallel threads; 0 = all CPU cores (os.cpu_count()). | ≥ 0 |

## `telemetry.toml` {#telemetry}

### `[telemetry]`

| Setting | Default | Description | Range |
|---|---|---|---|
| `server_host` | `"0.0.0.0"` | Where the telemetry server listens. |  |
| `server_port` | `8000` | See `server_host` above. |  |
| `reporter_url` | `"http://localhost:8000"` | Where the engine sends events / probes for the server. Events are also always saved to the run's events.jsonl (src/evosynth/experiments/run_context.py → RunContext), server or not. The dashboard's address is set separately in dashboard/src/App.jsx (EventSource URL). |  |
| `probe_timeout` | `0.5` | Seconds to wait for the server probe at start-up / for each event POST. |  |
| `post_timeout` | `1.0` | See `probe_timeout` above. |  |
| `reprobe_seconds` | `10` | While the server is unreachable, check again in the background every N seconds, so a dashboard started after the run began still receives events. 0 = probe only once. | ≥ 0 |
