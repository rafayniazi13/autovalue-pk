"""Proofs that no fitted step sees held-out data. These are the 'no leakage' definition-of-done tests."""
import numpy as np
import pandas as pd
import pytest
from conftest import needs_2022
from pandas.testing import assert_frame_equal

from carprice.cleaning import clean_rows
from carprice.config import resolve
from carprice.evaluate import cv_iter, fit_predict, listing_groups
from carprice.features import EquipmentFlags
from carprice.pipeline import build_pipeline, feature_columns


@needs_2022
def test_row_cleaning_is_local(cfg):
    """Cleaning a row must not depend on which other rows are present (no hidden statistics)."""
    raw = pd.read_csv(resolve(cfg, "raw")).iloc[:1500]
    full = clean_rows(raw, cfg)
    part = clean_rows(raw.iloc[:600], cfg)
    assert len(part) > 100
    assert_frame_equal(full.loc[part.index], part)


def test_equipment_vocab_uses_fit_data_only():
    train = pd.DataFrame({"Features": ["ABS|Air Bags"] * 5 + ["ABS"] * 5})
    held_out = pd.DataFrame({"Features": ["Sunroof"] * 50})
    t = EquipmentFlags(top_k=5).fit(train)
    assert "Sunroof" not in t.vocab_
    out = t.transform(held_out)
    assert out.shape == (50, len(t.vocab_)) and out.sum() == 0     # unseen item produces no flag


def test_imputer_statistics_come_from_training_fold(cfg, toy):
    train, test = toy.iloc[:300].copy(), toy.iloc[300:].copy()
    test["Mileage"] = 9e9                                           # extreme held-out values
    cols = feature_columns(cfg)
    model = build_pipeline("linear_regression", cfg).fit(train[cols], train["Price"])
    prep = model.regressor_.named_steps["prep"]
    stats = prep.named_transformers_["num"].named_steps["impute"].statistics_
    i = cfg["features"]["numeric"].index("Mileage")
    assert stats[i] == pytest.approx(train["Mileage"].median())
    assert stats[i] != pytest.approx(pd.concat([train, test])["Mileage"].median())


def test_scaler_and_encoder_fit_on_training_fold_only(cfg, toy):
    train, test = toy.iloc[:300].copy(), toy.iloc[300:].copy()
    test["Make"] = "NeverSeenMake"
    cols = feature_columns(cfg)
    model = build_pipeline("linear_regression", cfg).fit(train[cols], train["Price"])
    prep = model.regressor_.named_steps["prep"]
    cats = prep.named_transformers_["cat"].named_steps["onehot"].categories_[0]
    assert "NeverSeenMake" not in set(cats)
    model.predict(test[cols])                                       # unseen category must not crash


@pytest.mark.parametrize("key", ["linear_regression", "decision_tree", "random_forest"])
def test_held_out_rows_never_influence_fit(cfg, toy, key):
    """Poison the test fold (targets, features, new categories). Predictions for a third, untouched
    slice must be identical (to float rounding), so the fit used nothing outside the training rows."""
    idx = np.arange(len(toy))
    tr, te, ex = idx[:250], idx[250:330], idx[330:]
    poisoned = toy.copy()
    poisoned.loc[poisoned.index[te], "Price"] = 1e12
    poisoned.loc[poisoned.index[te], "Mileage"] = 9e9
    poisoned.loc[poisoned.index[te], "Make"] = "Poison"
    poisoned.loc[poisoned.index[te], "Features"] = "Poison A|Poison B"
    a = fit_predict(key, cfg, toy, tr, ex)
    b = fit_predict(key, cfg, poisoned, tr, ex)
    np.testing.assert_allclose(a, b, rtol=1e-9)   # float summation order only; poison would change values by orders of magnitude


def test_grouped_cv_never_splits_a_listing_group(cfg, toy):
    toy = pd.concat([toy, toy.iloc[:150]], ignore_index=True)       # add reposted copies of 150 listings
    groups = listing_groups(toy)
    assert len(set(groups)) < len(toy)
    for _, _, tr, te in cv_iter(toy, {**cfg, "cv": {"n_splits": 4, "n_repeats": 2}}, "grouped"):
        assert not set(groups[tr]) & set(groups[te])


def test_random_cv_covers_every_row_once_per_repeat(cfg, toy):
    seen = {}
    for rep, _, _, te in cv_iter(toy, {**cfg, "cv": {"n_splits": 4, "n_repeats": 2}}, "random"):
        seen.setdefault(rep, []).extend(te.tolist())
    assert all(sorted(v) == list(range(len(toy))) for v in seen.values())
