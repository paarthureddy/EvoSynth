# Pilot (Phase 5): what changed after it ran

The pilot ran before the checkpoint fixes. Read its numbers with these differences in mind:

- **xgboost_1493** was included. It has since been dropped from `[benchmarks.tasks]` as saturated
  (tools/screen_tasks.py; 3.6 % of random configurations are within 0.1 points of the best) and
  replaced by xgboost_40982.
- **ng_*** runs used the plain [0,1]^d array parametrization. The default is now `typed`
  (`[optimizers.nevergrad] parametrization`); the main study runs both (`ng_*` and `ng_*__array`).
- The summary was regenerated with the newer statistics (hard target, gap-closed guard,
  vs_best_isolated_wtl, distinct plot styles); the runs themselves are unchanged.
