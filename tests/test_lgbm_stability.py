"""LightGBM min_child_weight setting (Poker Hand refit instability, diagnosed 2026-12-01)."""
import pytest

from evosynth.config import ConfigError, load_config
from evosynth.models.factory import build_model

P = {"model_type": "LightGBM", "learning_rate": 0.1, "n_estimators": 50, "max_depth": 4}


def test_lgbm_min_child_weight_reaches_search_and_refit_models():
    pytest.importorskip("lightgbm")
    s = load_config()
    assert s.evaluation.lgbm_min_child_weight == pytest.approx(0.1)
    for phase in ("search", "refit"):
        assert build_model(P, phase=phase, settings=s).get_params()["min_child_weight"] == pytest.approx(0.1)
    s2 = load_config(overrides=["evaluation.lgbm_min_child_weight=0.001"])
    assert build_model(P, phase="search", settings=s2).get_params()["min_child_weight"] == pytest.approx(0.001)


def test_lgbm_min_child_weight_is_validated():
    with pytest.raises(ConfigError):
        load_config(overrides=["evaluation.lgbm_min_child_weight=-1"])
