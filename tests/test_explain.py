import numpy as np
import pytest

from carprice.explain import explain_prediction, group_of, grouped_shap
from carprice.pipeline import build_pipeline, feature_columns


@pytest.fixture()
def fitted(cfg, toy):
    cols = feature_columns(cfg)
    return build_pipeline("catboost", cfg, {"iterations": 40, "depth": 4}).fit(toy[cols], toy["Price"]), toy[cols]


def test_shap_is_additive_for_xgboost_too(cfg, toy):
    cols = feature_columns(cfg)
    model = build_pipeline("xgboost", cfg, {"n_estimators": 40, "max_depth": 3}).fit(toy[cols], toy["Price"])
    phi, base = grouped_shap(model, toy[cols].iloc[:40], cfg)
    np.testing.assert_allclose(base + phi.sum(axis=1).values, np.log1p(model.predict(toy[cols].iloc[:40])), atol=1e-4)


def test_group_of_handles_underscored_names(cfg):
    cats = cfg["features"]["categorical"]
    assert group_of("cat__Car_Model_Corolla", cats) == "Car_Model"
    assert group_of("cat__Make_infrequent_sklearn", cats) == "Make"
    assert group_of("num__Year", cats) == "Year"
    assert group_of("equip__Has_ABS", cats) == "Features"


def test_shap_is_additive_and_covers_every_input_column(cfg, fitted):
    model, X = fitted
    phi, base = grouped_shap(model, X.iloc[:50], cfg)
    log_pred = np.log1p(model.predict(X.iloc[:50]))
    np.testing.assert_allclose(base + phi.sum(axis=1).values, log_pred, rtol=0, atol=1e-6)
    assert set(phi.columns) == set(feature_columns(cfg))


def test_prediction_explanation_sums_to_prediction(cfg, fitted):
    model, X = fitted
    ex = explain_prediction(model, X.iloc[[3]], cfg, top=4)
    total = ex["base_price"] + sum(s["effect_pkr"] for s in ex["steps"])
    assert total == pytest.approx(ex["prediction"], rel=1e-6)
    assert len(ex["steps"]) <= 5


def test_unseen_category_can_be_explained(cfg, fitted):
    model, X = fitted
    row = X.iloc[[0]].copy()
    row["Make"] = "BrandNewMake"
    ex = explain_prediction(model, row, cfg)
    assert np.isfinite(ex["prediction"])
