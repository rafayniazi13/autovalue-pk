import numpy as np
import pytest

from carprice.evaluate import listing_groups
from carprice.models import BOOSTER_KEYS
from carprice.pipeline import build_pipeline, feature_columns
from carprice.tune import tune


@pytest.mark.parametrize("key", BOOSTER_KEYS)
def test_boosters_fit_and_predict_finite(cfg, toy, key):
    cols = feature_columns(cfg)
    m = build_pipeline(key, cfg, {}).fit(toy[cols], toy["Price"])
    p = m.predict(toy[cols])
    assert np.isfinite(p).all() and (p > 0).all()


def test_tuner_returns_out_of_fold_predictions_for_every_row(cfg, toy):
    params, oof, mae = tune("lightgbm", toy, listing_groups(toy), cfg, n_trials=2)
    assert len(oof) == len(toy) and np.isfinite(oof).all() and mae > 0
    assert 200 <= params["n_estimators"] <= 700


def _mileage_grid(t, cols):
    import pandas as pd
    grid = pd.concat([t[cols].iloc[[0]]] * 30, ignore_index=True)
    grid["Mileage"] = np.linspace(0, 250000, 30)
    return grid


def test_mileage_constraint_makes_xgboost_monotone(cfg, toy):
    import copy
    c = copy.deepcopy(cfg)
    c["features"].update({"numeric_first": True, "monotone": {"Mileage": -1}, "monotone_models": ["xgboost"]})
    t = toy.copy()
    t["Price"] = t["Price"] + 2e-1 * t["Mileage"].fillna(0) * (t["Year"] < 2012)     # noise that rewards high mileage
    cols = feature_columns(c)
    grid = _mileage_grid(t, cols)
    m = build_pipeline("xgboost", c, {"n_estimators": 150, "max_depth": 4}).fit(t[cols], t["Price"])
    assert (np.diff(m.predict(grid)) <= 1e-6).all()                                    # never rises with mileage
    free = build_pipeline("xgboost", cfg, {"n_estimators": 150, "max_depth": 4}).fit(t[cols], t["Price"])
    assert (np.diff(free.predict(grid)) > 1e-6).any()                                   # the unconstrained model does rise


def test_constraint_only_reaches_listed_engines_and_needs_fixed_positions(cfg):
    import copy

    import pytest as _pt

    from carprice.pipeline import monotone_constraints
    c = copy.deepcopy(cfg)
    c["features"].update({"monotone": {"Mileage": -1}, "monotone_models": ["xgboost"]})
    assert monotone_constraints(c, "catboost") is None
    with _pt.raises(ValueError):
        monotone_constraints(c, "xgboost")
    c["features"]["numeric_first"] = True
    assert monotone_constraints(c, "xgboost") == "(0,-1)"
