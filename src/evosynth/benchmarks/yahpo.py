"""
YAHPO Gym rbv2 surrogate problems (to-do plan Phase 2).

Needs the optional benchmark dependencies (yahpo-gym, onnxruntime), installed in the project's
.venv/ (see plans/todo-implementation-plan.md, Phase 1). yahpo-gym 1.0.2 pins numpy < 2 and
ConfigSpace <= 0.6.1; it is installed without dependencies and works with numpy 2 and
ConfigSpace 1.x after one shim: ConfigurationSpace._sort_hyperparameters, removed in
ConfigSpace 1.x, is a no-op here (yahpo calls it, then builds its inputs from fixed name lists,
so the order it would set is never used).

YAHPO keeps its data path in a small settings file; it is pointed at .data/yahpo_config.yaml
(YAHPO_LOCAL_CONFIG) so parallel workers never rewrite a file in the user's home folder.

Settings: [benchmarks] yahpo_data_dir, metric, trainsize, repl; [benchmarks.noise].
"""
import os
import warnings
from functools import lru_cache

from evosynth.benchmarks.base import BenchmarkProblem
from evosynth.config import get_settings
from evosynth.paths import DATA_DIR, PROJECT_ROOT


@lru_cache(maxsize=None)
def _yahpo():
    """Import yahpo_gym once per process, with the ConfigSpace shim and a project-local config."""
    import ConfigSpace as CS
    if not hasattr(CS.ConfigurationSpace, "_sort_hyperparameters"):
        CS.ConfigurationSpace._sort_hyperparameters = lambda self: None
    os.environ.setdefault("YAHPO_LOCAL_CONFIG", str(DATA_DIR / "yahpo_config.yaml"))
    warnings.filterwarnings("ignore", module="yahpo_gym")
    warnings.filterwarnings("ignore", module="ConfigSpace")
    try:
        from yahpo_gym import benchmark_set, local_config
    except ImportError as e:
        raise ImportError("yahpo-gym is not installed: run benchmarks with the project's .venv "
                          "(.venv/Scripts/python -m evosynth bench); see plans/todo-implementation-plan.md") from e
    data = str((PROJECT_ROOT / get_settings().benchmarks.yahpo_data_dir).resolve())
    if not local_config.settings_path.exists() or data not in local_config.settings_path.read_text(encoding="utf-8"):
        local_config.init_config(data_path=data)      # written once; workers then only read it
    return benchmark_set


@lru_cache(maxsize=None)
def _benchmark(scenario, instance):
    """One BenchmarkSet (ONNX session) per (scenario, instance) and process."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):      # yahpo prints a citation notice
        b = _yahpo().BenchmarkSet(scenario, instance=str(instance))
    return b


class YahpoProblem(BenchmarkProblem):
    def __init__(self, name, scenario, instance, seed, settings=None):
        s = settings or get_settings()
        self.name, self.scenario, self.instance = name, scenario, str(instance)
        self.metric = s.benchmarks.metric
        self._fidelity = {"trainsize": float(s.benchmarks.trainsize), "repl": int(s.benchmarks.repl)}
        self._b = _benchmark(scenario, self.instance)
        self.space = self._b.get_opt_space(drop_fidelity_params=True)
        super().__init__(seed, s.benchmarks.noise.sigma, s.benchmarks.noise.search_folds)

    def _predict(self, params):
        cfg = dict(params)
        cfg.update(self._fidelity)
        cfg["task_id"] = self.instance
        y = self._b.objective_function(cfg)[0]
        return float(y[self.metric]) * 100.0, max(float(y["timetrain"]), 0.0)
