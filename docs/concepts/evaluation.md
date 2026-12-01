# Evaluation and Datasets

An **evaluator** turns a latent vector into a score: it decodes the configuration, trains the model and measures it. EvoSynth has three, and all of them return a score in percent (higher is better).

| Evaluator | Data | Score |
|---|---|---|
| `TabularEvaluator` | Seven real tabular datasets | 2-fold CV on the search rows, in the dataset's metric |
| `BenchmarkProblem` | 12 YAHPO Gym surrogate tasks | A surrogate's prediction plus calibrated noise |
| `ImageCNNEvaluator` | Fashion-MNIST | Validation accuracy of a CNN trained for 2 epochs |

## Real datasets

| Dataset | Source | Rows | Features | Classes | Metric |
|---|---|---|---|---|---|
| Covertype | UCI, via scikit-learn | 581,012 | 54 | 7 | accuracy |
| HIGGS (98k version) | OpenML 23512 | 98,050 | 28 | 2 | ROC AUC |
| Adult | OpenML 1590 | 48,842 | 14 | 2 | ROC AUC |
| Airlines | OpenML 1169 | 539,383 | 7 | 2 | ROC AUC |
| Poker Hand | OpenML 1569 | 1,025,000 | 10 | 9 | accuracy |
| MiniBooNE | OpenML 41150 | 130,064 | 50 | 2 | ROC AUC |
| Jannis | OpenML 41168 | 83,733 | 54 | 4 | accuracy |
| Fashion-MNIST | torchvision | 70,000 images | 28 × 28 | 10 | accuracy |

Binary datasets are scored with ROC AUC because several are imbalanced (Adult is 76/24), where accuracy would reward predicting the majority class. Each dataset is downloaded on first use into `.data/`; labels are re-coded to 0…K−1, categorical columns become integer codes and missing numbers take the column median.

**Splits.** Test rows are split off first and never seen by any search; search and train rows are stratified samples of the rest ([Selection and Final Model](/concepts/selection#the-three-sets-of-rows)). The exact row indices are published in EvoSynth-Bench.

## How a tabular configuration is scored

1. Decode the vector: model family, feature engineering and six hyperparameters.
2. For each of 2 stratified folds of the search rows:
   * fit the feature engineer on the training fold and apply it to the validation fold (no leakage);
   * build the model; XGBoost and LightGBM hold back 15% of the training fold for early stopping (10 rounds without improvement), never the fold being scored;
   * train, predict the validation fold, score it in the dataset's metric.
3. Return the mean of the fold scores × 100.

| Family | Model during the search |
|---|---|
| XGBoost | `XGBClassifier`, `gbtree` booster, early stopping on the held-back slice |
| LightGBM | `LGBMClassifier`, `min_child_weight` 0.1, early stopping on the held-back slice |
| Random Forest, ExtraTrees | scikit-learn, at most 150 trees during the search, depth 3 × `max_depth` (unlimited at 10), `max_features` = `colsample_bytree` |

A fold whose model raises an error scores 0; the error is printed and counted in `result.json` (`failed_folds`).

**Why LightGBM uses `min_child_weight` 0.1.** On Poker Hand the rarest classes have 1 and 14 rows in a training fold. With LightGBM's default of 0.001, those rows drove leaf values to extremes; early stopping then halted at 12–35 trees and near-identical configurations scored anywhere from 69% to 99%. With 0.1, every LightGBM configuration scores 99.2–99.3%. See [Corrections and History](/results/history).

## Feature engineering {#feature-engineering}

`GenericFeatureEngineer` is dataset-agnostic: it uses no column names and no domain rules.

| Strategy | Adds |
|---|---|
| `none` | Nothing |
| `stats` | Four row statistics over the continuous columns: mean, standard deviation, minimum, maximum |
| `interactions` | The `stats` features, plus, for every pair of the 6 highest-variance continuous columns, their difference and their Euclidean norm |

A column counts as continuous if it has more than 15 distinct values in the first 2,000 rows. On Covertype, `interactions` grows 54 features to 88. Every Covertype search chose `interactions`; without feature engineering Covertype loses 1.3 points and Poker Hand 30.

## The surrogate benchmark

A **surrogate** is a model of a model's performance. YAHPO Gym trained neural networks on the rbv2 collection of real training runs; given a configuration, it predicts the accuracy real 10-fold cross-validation would give and the training time, in a few milliseconds instead of minutes.

**The noise model.** The surrogate's prediction is noise-free and serves as the configuration's **test score**. What a method sees during the search is the **search score**: the test score plus Gaussian noise with standard deviation σ = 0.36 points for a 2-fold evaluation (σ · √(2/5) ≈ 0.23 for 5-fold confirmation). The noise is fixed per seed, task and configuration, like the fixed folds of a real search. So methods can be fooled by noise exactly as on real data, and overtuning can be measured, because the true score of every configuration is known.

**Where σ = 0.36 comes from.** On each real dataset, 20 random configurations were scored with 2-fold CV on 10,000 search rows over 5 different splits. The mean standard deviation of a configuration's score across splits was 0.45 (Covertype), 0.14 (Adult), 0.62 (Poker Hand) and 0.24 (HIGGS) points; σ is their mean.

**Cost.** Each evaluation also reports the surrogate's predicted training time. The cost-aware reward and every compute measure use it.

**The 12 tasks.**

| Scenario | Dimensions | Tasks (OpenML ids) |
|---|---|---|
| `rbv2_super` | 39 | 14, 300, 375, 1475, 1501, 40975 |
| `rbv2_xgboost` | 15 | 1480, 40978, 40982 |
| `rbv2_ranger` | 9 | 31, 334, 41027 |

Tasks were screened before the main study: `xgboost_1493` was replaced by `xgboost_40982` because every method reached the maximum on it.

## Architecture search

`ImageCNNEvaluator` builds a two-layer CNN from the [CNN space](/concepts/search-space#cnn-space-for-architecture-search-7-dimensions), trains it for 2 epochs on 10,000 Fashion-MNIST images and returns its accuracy on 2,500 validation images; the official test set is held out. Each configuration trains with a seed derived from `run.seed`, so the same configuration always gets the same score.

## Writing your own

Any object with a `.space` and an `evaluate(individual)` method works. See [Custom Evaluator](/developer/custom-evaluator).
