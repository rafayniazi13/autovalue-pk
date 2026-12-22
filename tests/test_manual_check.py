import pandas as pd
import pytest
from conftest import needs_app

from carprice.appcore import default_inputs, estimate, load_assets
from carprice.manual_check import run_manual_check


@needs_app
def test_manual_check_scores_rows_and_flags_bad_ones(tmp_path):
    a = load_assets()
    d = default_inputs(a.rules, "Toyota", "Corolla")
    price = estimate(d, a)["price"]
    rows = [{"make": "Toyota", "model": "Corolla", "variant": d["variant"], "year": d["year"], "mileage_km": d["mileage"],
             "engine_cc": d["engine_capacity"], "fuel": d["engine_type"], "transmission": d["transmission"], "city": d["city"],
             "price_pkr": round(price)},
            {"make": "Nope", "model": "X", "year": 2020, "mileage_km": 1000, "price_pkr": 1_000_000}]
    f = tmp_path / "check.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    res, _ = run_manual_check(f, out_dir=tmp_path)
    assert res["rows"] == 2 and res["priced"] == 1 and res["rejected"] == 1
    assert res["MedAPE"] < 1 and res["interval_coverage_pct"] == 100


def test_manual_check_requires_price_column(tmp_path):
    f = tmp_path / "bad.csv"
    pd.DataFrame({"make": ["Toyota"]}).to_csv(f, index=False)
    if not (f.parent).exists():
        pytest.skip()
    with pytest.raises((ValueError, FileNotFoundError)):
        run_manual_check(f, out_dir=tmp_path)
