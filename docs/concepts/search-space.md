# Search Space and Encoding

## Why an encoding is needed

PSO moves particles with velocities, DE adds scaled differences of vectors, GA blends parents and CMA-ES samples from a multivariate normal distribution. All four need continuous vectors. A hyperparameter configuration, however, mixes types:

* **continuous:** learning rate 0.01–0.3 (log scale), subsample 0.5–1.0;
* **integer:** tree depth 3–10, number of trees 50–500;
* **categorical:** model family (XGBoost, Random Forest, LightGBM, ExtraTrees), feature engineering (none, stats, interactions).

## The latent space [0,1]<sup>d</sup>

EvoSynth gives every hyperparameter one dimension of a unit hypercube. An individual is a vector **z** ∈ [0,1]<sup>d</sup>, and the optimizers never see real hyperparameter values. The evaluator decodes the vector (`evosynth.core.decoding.decode_vector_to_dict`):

| Type | Decoding |
|---|---|
| Linear float | x = L + z · (U − L) |
| Log-scale float | x = exp(ln L + z · (ln U − ln L)) |
| Integer | the scaled value, rounded |
| Categorical with K choices | [0,1] is cut into K equal bins: index = min(⌊z · K⌋, K − 1) |

For the model family (K = 4): z in [0, 0.25) → XGBoost, [0.25, 0.5) → Random Forest, [0.5, 0.75) → LightGBM, [0.75, 1] → ExtraTrees.

**Example.** z<sub>model</sub> = 0.81 decodes to ExtraTrees; z<sub>learning_rate</sub> = 0.5 decodes to exp(ln 0.01 + 0.5 · (ln 0.3 − ln 0.01)) ≈ 0.055.

Binning lets continuous operators move between model families and other choices with no special rules: a PSO particle drifting from 0.7 to 0.8 switches the model from LightGBM to ExtraTrees.

**Dimension order.** The vector's dimensions follow `list(space.keys())`, which in the ConfigSpace version used is alphabetical: `colsample_bytree, fe_strategy, learning_rate, max_depth, model_type, n_estimators, reg_alpha, subsample`. A unit test checks this order.

## EvoSynth's tabular space (8 dimensions)

| Hyperparameter | Type | Range or choices | Used by |
|---|---|---|---|
| `model_type` | categorical | XGBoost, RandomForest, LightGBM, ExtraTrees | Chooses the model family |
| `fe_strategy` | categorical | none, stats, interactions | The [feature engineer](/concepts/evaluation#feature-engineering) |
| `learning_rate` | float, log | 0.01 – 0.3 | XGBoost, LightGBM |
| `n_estimators` | integer | 50 – 500 | All (forests capped at 150 during search) |
| `max_depth` | integer | 3 – 10 | All (forests use 3 × depth, unlimited at 10) |
| `subsample` | float | 0.5 – 1.0 | XGBoost, LightGBM |
| `colsample_bytree` | float | 0.3 – 1.0 | XGBoost, LightGBM; `max_features` for forests |
| `reg_alpha` | float | 0 – 10 | XGBoost, LightGBM (L1) |

The ranges live in `settings/search_spaces.toml`; changing them there changes the space.

**Inactive dimensions.** For forests, `learning_rate`, `subsample` and `reg_alpha` have no effect; those dimensions drift neutrally during the search. This is a known limitation of a flat encoding.

## Benchmark spaces (YAHPO Gym `rbv2`)

The surrogate benchmark uses three larger spaces with the ranges of the original rbv2 experiments:

| Scenario | Dimensions | Learners |
|---|---|---|
| `rbv2_super` | 39 | k-NN, glmnet, ranger (random forest), rpart (decision tree), SVM, XGBoost: the learner itself is a choice |
| `rbv2_xgboost` | 15 | XGBoost |
| `rbv2_ranger` | 9 | Random forest (ranger) |

These spaces are **conditional**: a hyperparameter is active only when its learner is chosen. The latent vector still has one dimension per hyperparameter; inactive dimensions are ignored when decoding, and the decoded configuration holds only the active ones.

## CNN space for architecture search (7 dimensions)

| Hyperparameter | Choices or range |
|---|---|
| `conv1_channels` | 16, 32, 64 |
| `conv2_channels` | 32, 64, 128 |
| `fc_units` | 64, 128, 256 |
| `dropout_rate` | 0.0 – 0.5 |
| `learning_rate` | 10<sup>−4</sup> – 10<sup>−1</sup> (log) |
| `optimizer` | Adam, SGD, RMSprop |
| `activation` | ReLU, LeakyReLU |

The same engine searches this space unchanged; on Fashion-MNIST it reached 81.8% validation accuracy with 160 evaluations of 2-epoch training.

## Your own space

Any `ConfigSpace.ConfigurationSpace` works. See [Search Spaces](/reference/search-space) for the API and [Custom Evaluator](/developer/custom-evaluator) for a complete example.
