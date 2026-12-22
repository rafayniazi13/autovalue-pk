import numpy as np
import pandas as pd

from carprice.cleaning import drop_duplicates
from carprice.config import load_config
from carprice.drift import cohort_ratios, harmonise, summarise_ratio
from carprice.features import VariantTokens
from carprice.ingest2026 import clean_2026


def raw_row(**over):
    row = {"listing_id": 1, "title": "t", "brand": "Toyota", "model": "Corolla", "variant": "Altis 1.8", "year": 2018,
           "price_pkr": 4_000_000, "price_outlier_flag": False, "mileage_km": 60000.0, "mileage_flag": np.nan,
           "fuel_type": "Petrol", "transmission": "Automatic", "engine_cc": 1800.0, "engine_cc_flag": np.nan,
           "city": "Lahore", "link": "x", "scraped_at": "2026-09-28"}
    row.update(over)
    return row


def test_clean_2026_applies_row_rules_only():
    cfg = load_config("config/config_2026.yaml")
    raw = pd.DataFrame([raw_row(), raw_row(price_pkr=50_000), raw_row(price_pkr=999_000_000), raw_row(year=2040),
                        raw_row(mileage_km=900000.0), raw_row(engine_cc=100.0), raw_row(variant=np.nan)])
    out = clean_2026(raw, cfg)
    assert len(out) == 3                                   # cheap price, huge price, bad year, huge mileage dropped
    assert out["Engine_Capacity"].isna().sum() == 1        # implausible engine size becomes missing, not dropped
    assert (out["Variant"] == "").sum() == 1 and out["Year"].dtype.kind == "i"


def test_clean_2026_dedup_ignores_title_only():
    cfg = load_config("config/config_2026.yaml")
    out = clean_2026(pd.DataFrame([raw_row(title="a"), raw_row(title="b"), raw_row(mileage_km=1.0)]), cfg)
    assert len(drop_duplicates(out, "exact")) == 2


def test_variant_tokens_learn_from_fit_data_only():
    train = pd.DataFrame({"Variant": ["VTi Oriel"] * 40 + ["Altis"] * 40})
    t = VariantTokens(top_k=10, min_count=30).fit(train)
    assert set(t.vocab_) == {"vti", "oriel", "altis"}
    held_out = pd.DataFrame({"Variant": ["Sunroof Special"] * 50 + ["VTi"]})
    out = t.transform(held_out)
    assert out.shape == (51, 3) and out[:50].sum() == 0 and out[50].sum() == 1
    assert list(t.get_feature_names_out()) == ["Var_" + w for w in t.vocab_]


def test_harmonise_renames_known_aliases():
    d = harmonise(pd.DataFrame({"Make": ["Suzuki", "Toyota"], "Car_Model": ["Wagon R", "Corolla"]}))
    assert list(zip(d["Make"], d["Car_Model"])) == [("Suzuki", "Wagon"), ("Toyota", "Corolla")]


def test_cohort_ratio_maths():
    d22 = pd.DataFrame({"Make": "A", "Car_Model": "M", "Year": 2015, "Price": [100.0] * 10})
    d26 = pd.DataFrame({"Make": "A", "Car_Model": "M", "Year": 2015, "Price": [150.0] * 10})
    j = cohort_ratios(d22, d26, ["Make", "Car_Model", "Year"], 10)
    assert j["ratio"].iloc[0] == 1.5
    s = summarise_ratio(j)
    assert s["cohorts"] == 1 and abs(s["weighted_geo_mean_ratio"] - 1.5) < 1e-9
    assert cohort_ratios(d22, d26, ["Make", "Car_Model", "Year"], 11).empty      # not enough listings
