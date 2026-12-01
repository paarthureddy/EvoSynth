# FAQ

## About the idea

### Is combining optimizers new?

No. Algorithm portfolios (for example population-based algorithm portfolios, PAP) and AMALGAM share a budget among evolutionary algorithms, and Nevergrad's NGOpt picks an optimizer from the problem's dimension, budget and variable types. EvoSynth's contribution is measuring, carefully and task by task, whether an *online* portfolio pays off for hyperparameter optimization, and in what. See [Comparison with AutoML Tools](/research/comparative_analysis).

### Is this ensembling?

No. Ensembling combines the predictions of several *models*. EvoSynth combines several *search strategies* and delivers **one** model: the configuration it selects, refitted once. Serving it costs what that single model costs.

### Why four optimizers, and why these four?

They cover the main families of evolutionary search: recombination (GA), swarm momentum (PSO), vector differences (DE) and an adaptive distribution (CMA-ES). They behave differently enough that the best one changes from task to task: on the benchmark, PSO alone was best on 6 tasks, DE on 5 and GA on 1.

### Then why not just use DE, which had the best mean rank?

You could, if you knew in advance that DE suits your task. EvoSynth reached DE's accuracy without that knowledge, with about a quarter less training compute (cost-aware reward). It does not beat DE's accuracy, and it does not choose the best optimizer per task better than always running DE. See [Limitations](/results/limitations).

### Why islands *and* a shared population?

The island mode was the original design. Reviewers objected that islands keep the optimizers apart, so they never work on the same individuals. The shared-population mode answers that: all four create offspring from one population and are credited by survival. On the benchmark the two modes are statistically level ([Shared-Population Mode](/concepts/shared-population)).

## About the results

### Is EvoSynth faster?

Not at equal parallelism. With one evaluation thread for every method, EvoSynth's total search time on four real datasets (125 min) lies between Optuna's (113) and random search's (142). Earlier runs looked 2–4× faster only because EvoSynth evaluated 8 candidates in parallel and the baselines one at a time. See [Real-Data Study](/results/real-data).

### What exactly is the compute saving?

The surrogate benchmark reports each evaluation's predicted training time. Summed over a run, that is the run's total compute. Per task, cost-aware EvoSynth needs 0.77× DE's total compute at the same score (lower on 11 of 12 tasks, p = 0.002), and 0.73× on fresh seeds (10 of 12, p = 0.034). Compute *to reach a target score* is not significantly lower. See [Surrogate Benchmark](/results/benchmark#compute).

### Why a surrogate benchmark and not real training?

A real 12-task × 5-seed × 18-method study with 500 evaluations each would take months on one laptop. YAHPO Gym's surrogates predict what real cross-validation would give in milliseconds, from a large collection of real training runs. Noise calibrated on our real datasets is added to the search score, so methods can be fooled by noise as on real data, while the noise-free prediction serves as the test score. The real-data study on four datasets checks that the conclusions carry over.

### Why do the tuned methods tie on Covertype?

With forests capped at 150 trees during the search and the same depth and feature-sampling genes, the best configurations of every good search build the same effective model, so they reach the same score (93.89%).

### Were any claims corrected?

Yes, several, and the site lists them all: the v1 numbers after the panel review, a pooled-median compute claim, wall-clock comparisons with unequal parallelism, and others. See [Corrections and History](/results/history).

## Using it

### Can I tune my own model?

Yes. Write an evaluator with a ConfigSpace search space and an `evaluate(individual)` method, and pass it to `make_controller`. See [Custom Evaluator](/developer/custom-evaluator).

### Can I add a fifth optimizer?

Yes, through the ask/tell interface. The island mode currently assumes four families in its tier split, so a fifth needs that generalised; the shared mode is easier to extend. See [Adding an Optimizer](/developer/adding-optimizer).

### Does it need a GPU?

No. Everything runs on a CPU. Architecture search on Fashion-MNIST trains small CNNs for 2 epochs each on 10,000 images, about 5 seconds per candidate.

### How do I reproduce a run?

Use the same seed: `--seed 42` reproduces a run exactly, because every component draws from its own generator derived from `run.seed`. Each run's `manifest.json` records every setting, the git commit and the package versions. All published runs are in [EvoSynth-Bench](https://doi.org/10.5281/zenodo.24728489); see [Reproducing the Results](/results/reproduce).

### Why can't I write into `results/`?

`results/` holds the v2 runs published on Zenodo and is frozen by a marker file, so they cannot be overwritten by accident. New runs go to `results_v3/` by default.
