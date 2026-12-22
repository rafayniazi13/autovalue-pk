import numpy as np
import pytest

from carprice.pipeline import build_pipeline, feature_columns


@pytest.mark.parametrize("key", ["linear_regression", "decision_tree", "random_forest"])
def test_pipeline_predicts_positive_finite_prices_with_missing_values(cfg, toy, key):
    cols = feature_columns(cfg)
    m = build_pipeline(key, cfg).fit(toy[cols], toy["Price"])
    X = toy[cols].copy()
    X.loc[X.index[:5], ["Mileage", "Engine_Capacity"]] = np.nan
    p = m.predict(X)
    assert np.isfinite(p).all() and (p > 0).all()


def test_pipeline_is_deterministic(cfg, toy):
    cols = feature_columns(cfg)
    a = build_pipeline("random_forest", cfg).fit(toy[cols], toy["Price"]).predict(toy[cols])
    b = build_pipeline("random_forest", cfg).fit(toy[cols], toy["Price"]).predict(toy[cols])
    np.testing.assert_allclose(a, b, rtol=1e-9)   # threaded tree averaging differs at ~1e-15
