# Testing and Contributing

## Running the tests

```bash
pip install -e ".[dev]"
python -m pytest                        # 145 tests, under a minute
.venv\Scripts\python -m pytest          # also runs the 9 tests that need YAHPO Gym
```

The tests use the toy objective and small synthetic data, so they need no downloads. They cover:

| Area | What is checked |
|---|---|
| Settings | Loading, merging, validation, presets, `--set` overrides |
| Search spaces | Dimensions, ranges, decoding, the alphabetical dimension order |
| Seeding | One seed reproduces a run exactly; components do not disturb each other's randomness |
| Engine | Bandit decisions, the five signals, stratified split, automatic k, `inject`, CMA-ES updates, the shared mode, the cost-aware reward, rank normalisation |
| Optimizers | PSO moves its seeds and visits every particle; DE one-to-one selection |
| Data | Splits (test rows never in the search), metrics, early stopping on a training slice, failed folds, unseen classes, LightGBM stability |
| Experiments | Confirm-before-select strategies, refit, baselines, the ablation (resume, passive scoring), summary tables, ERT and per-task compute, frozen results folders, run folders and the `evosynth` command |

## Conventions

* **Every tunable value goes in `settings/`**, with a comment saying what it controls, where it is used (`Used in: file → function`) and its range. Then regenerate the [Settings Reference](/reference/settings):

  ```bash
  py -3.14 tools/make_settings_reference.py
  ```
* **All randomness from seeded generators** (`evosynth.seeding.stream`), never global NumPy state.
* **Defaults must not change existing results.** A new option is off by default; check that a seeded run with the defaults gives the same result as before.
* **Published results are frozen.** `results/` cannot be written; new runs go to `results_v3/` or `--results-dir`.
* **Measure, do not assert.** Every number in the documentation comes from a run folder or a summary table that a command produced.

## Changing the documentation

`docs/` in the main repository is the master copy of this site. Edit the pages there, preview them, then copy them into the website repository, which deploys to GitHub Pages on every push:

```bash
cd docs && npm install && npm run docs:dev          # preview at http://localhost:5173/EvoSynth/
py -3.14 tools/sync_docs_site.py                    # copy pages, figures and config into evosynth-docs/
```

The sync keeps the website's own base path (`/evosynth-docs/`) and logo.

## Contributing

See `CONTRIBUTING.md` in the repository. In short: open an issue first for larger changes, add tests for new behaviour, keep the tests passing, and describe in the pull request which results, if any, the change affects.
