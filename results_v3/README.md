# results_v3/: runs after the to-do implementation

Runs made after the to-do list (proposals N1–N10 plus the shared-population variant) was
implemented; see `plans/todo-implementation-plan.md`. `results/` (v2, published on Zenodo v2.1.0)
is frozen and stays as the "before" side of every comparison.

Same layout as `results/`: `<experiment>/<dataset>/<variant>/seed_<k>/` with `manifest.json`,
`result.json`, `run.log`, `events.jsonl` and `population.csv`. Each `manifest.json` records the
full settings, so every result can be traced to the settings that produced it.

| Folder | Made by |
|---|---|
| `<experiment>/...` | `tools/run_experiments.py <plan>` (writes here by default) or any `evosynth` command with `--results-dir results_v3` |
| `summary/` | `evosynth summary --results-dir results_v3` |
| `comparison/` | `evosynth compare` (results/ vs results_v3/) |

Committed: `manifest.json`, `result.json`, `summary/`, `comparison/` and this README. Logs, events,
population CSVs and checkpoints stay local. Everything except the `model.pkl` checkpoints is published in
EvoSynth-Bench v3.0.0 (doi:10.5281/zenodo.24728489), made with `tools/export_bench_release.py`.
