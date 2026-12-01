"""
Central filesystem locations for EvoSynth.

Every module that needs the project root, the dataset cache or the results
folder imports it from here instead of computing it from its own __file__.
Paths assume the package is installed in editable mode from the repository
(`pip install -e .`), i.e. this file lives at <repo>/src/evosynth/paths.py.
"""
from pathlib import Path

# <repo>/src/evosynth/paths.py -> parents[0]=evosynth, [1]=src, [2]=<repo>
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Local dataset cache (git-ignored). sklearn/OpenML/torchvision downloads land here.
DATA_DIR = PROJECT_ROOT / ".data"

# Default output folder for engine logs and population CSVs.
RESULTS_DIR = PROJECT_ROOT / "results"

# Output folder for the runs after the to-do implementation (v3). results/ holds the v2 runs
# published on Zenodo v2.1.0 and is frozen; tools/run_experiments.py writes here by default.
RESULTS_V3_DIR = PROJECT_ROOT / "results_v3"

# A results folder that holds a published set of runs contains this file. Nothing may write into
# such a folder (RunContext and `evosynth summary` check it), so published results cannot be
# overwritten by accident. Delete the file only on purpose.
FROZEN_MARKER = "FROZEN.md"


class FrozenResultsError(RuntimeError):
    """Raised when a run or summary would write into a frozen results folder."""


def assert_writable(results_root):
    """Raise FrozenResultsError if `results_root` contains the FROZEN.md marker."""
    marker = Path(results_root) / FROZEN_MARKER
    if marker.exists():
        raise FrozenResultsError(
            f"{Path(results_root)} is frozen (see {marker.name}): it holds published runs. "
            f"Write new runs elsewhere, e.g. --results-dir results_v3")

# Settings folder: every *.toml file in it is merged into one set of settings
# (see settings/README.md).
SETTINGS_DIR = PROJECT_ROOT / "settings"
