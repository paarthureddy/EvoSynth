# results/ is frozen

This folder holds the **v2 runs**: the Phase 5 smoke run (seed 42, Covertype and Adult, 10,000 search
rows, 500 evaluations, plus the ablation, speed-up and NAS runs), published on Zenodo v2.1.0
(concept DOI 10.5281/zenodo.23645119). `archive/` holds the v1 (panel review) runs.

Because this file exists, `RunContext` and `evosynth summary` refuse to write here
(`evosynth.paths.assert_writable`), so these results cannot be overwritten by accident.

New runs go to `results_v3/` (the default of `tools/run_experiments.py`, or `--results-dir results_v3`
on any `evosynth` command). `evosynth compare` builds the before/after tables from both folders.

Delete this file only on purpose.
