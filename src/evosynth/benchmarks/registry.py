"""Benchmark task suite ([benchmarks.tasks]) and problem construction."""
from evosynth.config import get_settings


def tasks(settings=None):
    """{task name: (scenario, instance)} in the order of settings/benchmarks.toml."""
    s = settings or get_settings()
    return {name: (spec[0], str(spec[1])) for name, spec in s.benchmarks.tasks.to_dict().items()}


def make_problem(task, seed, settings=None):
    """A fresh BenchmarkProblem for one run (its trace starts empty)."""
    s = settings or get_settings()
    all_tasks = tasks(s)
    if task not in all_tasks:
        raise KeyError(f"unknown benchmark task {task!r}; known: {sorted(all_tasks)}")
    scenario, instance = all_tasks[task]
    if scenario.startswith("rbv2_"):
        from evosynth.benchmarks.yahpo import YahpoProblem
        return YahpoProblem(task, scenario, instance, seed, s)
    raise KeyError(f"no problem type for scenario {scenario!r}")
