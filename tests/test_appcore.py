import io

import pandas as pd
import pytest
from conftest import needs_app

from carprice.appcore import (
    batch_predict,
    batch_template,
    classify_deal,
    comparable_summary,
    default_inputs,
    depreciation_curve,
    estimate,
    explain,
    load_assets,
    sanitize_cell,
)
from carprice.guards import InputValidationError, eligible_makes, eligible_models, validate_inputs

pytestmark = needs_app


@pytest.fixture(scope="module")
def A():
    return load_assets()


@pytest.fixture()
def corolla(A):
    return default_inputs(A.rules, "Toyota", "Corolla")


def errs(A, inp, **over):
    return validate_inputs({**inp, **over}, A.rules)[0]


# ---- guards
def test_default_inputs_of_every_offered_model_validate(A):
    bad = []
    for mk in eligible_makes(A.rules):
        for md in eligible_models(A.rules, mk):
            e = validate_inputs(default_inputs(A.rules, mk, md), A.rules)[0]
            if e:
                bad.append((mk, md, e))
    assert not bad, bad[:3]


@pytest.mark.parametrize("over,text", [
    ({"year": 2030}, "newer model years"), ({"year": 1900}, "appears in the training data"),
    ({"year": 2016.5}, "whole number"), ({"mileage": -5}, "negative"), ({"mileage": 9e9}, "outside the supported"),
    ({"mileage": 480000, "year": 2024}, "cannot realistically"), ({"engine_capacity": 8000}, "outside the supported"),
    ({"engine_capacity": 5000}, "not an engine size"), ({"transmission": "Hovercraft"}, "Transmission"),
    ({"engine_type": "Steam"}, "Fuel type"), ({"city": "Atlantis"}, "City"), ({"variant": "x" * 200}, "Variant"),
    ({"mileage": float("nan")}, "must be a number"), ({"year": None}, "must be a number"),
    ({"car_model": "Nonexistent"}, "not a known")])
def test_invalid_inputs_are_rejected(A, corolla, over, text):
    assert any(text.lower() in e.lower() for e in errs(A, corolla, **over)), errs(A, corolla, **over)


def test_unknown_engine_size_is_allowed(A, corolla):
    assert not errs(A, corolla, engine_capacity=None)


def test_unseen_variant_is_a_warning_not_an_error(A, corolla):
    e, w = validate_inputs({**corolla, "variant": "Totally New Trim"}, A.rules)
    assert not e and any("not seen" in x for x in w)


def test_estimate_raises_instead_of_guessing(A, corolla):
    with pytest.raises(InputValidationError):
        estimate({**corolla, "year": 2035}, A)


# ---- prediction sanity
def test_estimate_is_ordered_and_positive(A, corolla):
    e = estimate(corolla, A)
    assert 0 < e["low"] < e["price"] < e["high"] and e["confidence"] in ("High", "Medium", "Low")


def test_newer_lower_mileage_costs_more(A, corolla):
    old = estimate({**corolla, "year": 2008, "mileage": 150000}, A)["price"]
    new = estimate({**corolla, "year": 2024, "mileage": 15000}, A)["price"]
    assert new > old * 1.5


def test_years_up_to_2026_are_supported(A, corolla):
    assert estimate({**corolla, "year": 2026, "mileage": 5000}, A)["price"] > 0


def test_adjustment_factor_scales_everything_and_validates(A, corolla):
    a, b = estimate(corolla, A), estimate(corolla, A, adjustment=1.5)
    assert b["price"] == pytest.approx(a["price"] * 1.5) and b["high"] == pytest.approx(a["high"] * 1.5)
    for bad in (0, -1, 50):
        with pytest.raises(InputValidationError):
            estimate(corolla, A, adjustment=bad)


def test_wider_interval_at_90(A, corolla):
    e80, e90 = estimate(corolla, A, level=80), estimate(corolla, A, level=90)
    assert e90["high"] - e90["low"] > e80["high"] - e80["low"]


def test_explanation_sums_to_scaled_prediction(A, corolla):
    ex = explain(corolla, A, adjustment=1.2)
    total = ex["base_price"] + sum(s["effect_pkr"] for s in ex["steps"])
    assert total == pytest.approx(ex["prediction"], rel=1e-5)          # XGBoost's SHAP is float32: about 50 PKR at 5M
    assert ex["prediction"] == pytest.approx(estimate(corolla, A, adjustment=1.2)["price"], rel=1e-6)


def test_electric_models_work_without_engine_size(A):
    for s in A.rules["models"].values():
        if "Electric" in s["engine_types"] and s["n"] >= 3 and not s["cc_allowed"]:
            inp = default_inputs(A.rules, s["make"], s["model"])
            assert inp["engine_capacity"] is None
            assert estimate(inp, A)["price"] > 0
            return
    pytest.skip("no electric model without engine size in the data")


# ---- deal analyzer, summaries, depreciation
@pytest.mark.parametrize("factor,label", [(0.5, "Underpriced"), (2.0, "Overpriced"), (1.0, "Fair")])
def test_deal_labels(A, corolla, factor, label):
    e = estimate(corolla, A)
    assert classify_deal(e["price"] * factor, e)["label"] == label


def test_deal_low_and_high_side(A, corolla):
    e = estimate(corolla, A)
    assert classify_deal(e["price"] * 0.9, e)["label"] == "Fair, low side"
    assert classify_deal(e["price"] * 1.1, e)["label"] == "Fair, high side"


def test_comparable_summary_is_a_summary_only(A, corolla):
    c = comparable_summary(corolla, A)
    assert c["n"] > 10 and c["p25"] <= c["median"] <= c["p75"]
    assert set(c) <= {"n", "median", "p25", "p75", "min", "max", "median_mileage"}     # no listing rows


def test_depreciation_curve_trends_upward_with_year(A, corolla):
    d = depreciation_curve(corolla, A)
    recent = d[d["Year"] >= 2008]
    assert recent["Model price"].corr(recent["Year"]) > 0.9
    assert d["Price vs newest year (%)"].iloc[-1] == pytest.approx(100)


# ---- batch
def test_batch_mixed_rows_never_crash(A):
    raw = pd.DataFrame({"make": ["Toyota", "Toyota", "Nope", "Honda", "Toyota", "=HYPERLINK(1)"],
                        "model": ["Corolla", "Corolla", "X", "Civic", "Corolla", "Z"],
                        "year": [2018, 2035, 2018, "abc", 2018, 2018],
                        "mileage": [80000, 80000, 1, 1, -4, 1]})
    out, s = batch_predict(raw, A)
    assert s == {"rows": 6, "priced": 1, "errors": 5}
    assert out.loc[0, "estimated_price"] > 0 and out.loc[1:, "estimated_price"].isna().all()
    assert out.loc[5, "make"].startswith("'")          # formula injection neutralised


def test_batch_template_roundtrip(A):
    t = batch_template(A)
    _out, s = batch_predict(pd.read_csv(io.StringIO(t.to_csv(index=False))), A)
    assert s["priced"] == 1 and s["errors"] == 0


@pytest.mark.parametrize("bad", [pd.DataFrame({"make": ["Toyota"]}), pd.DataFrame(columns=["make", "model", "year", "mileage"])])
def test_batch_rejects_bad_files(A, bad):
    with pytest.raises(InputValidationError):
        batch_predict(bad, A)


def test_batch_row_limit(A):
    big = pd.DataFrame({"make": ["Toyota"] * 2001, "model": ["Corolla"] * 2001, "year": 2018, "mileage": 1000})
    with pytest.raises(InputValidationError):
        batch_predict(big, A)


def test_batch_bad_engine_size_text_is_flagged(A):
    raw = pd.DataFrame({"make": ["Toyota"], "model": ["Corolla"], "year": [2018], "mileage": [50000],
                        "engine_capacity": ["big"]})
    out, s = batch_predict(raw, A)
    assert s["errors"] == 1 and "number" in out.loc[0, "status"]


def test_sanitize_cell():
    assert sanitize_cell("=1+1") == "'=1+1" and sanitize_cell("Toyota") == "Toyota" and sanitize_cell(5) == 5


# ---- import cost (no data needed, kept here for locality)
RATES = {"cd": 20, "acd": 2, "rd": 8, "rd_extra": 30, "fed": 0, "st": 18, "nev": 1, "wht": 5}


def test_duty_cascade_applies_each_rate_on_its_base():
    from carprice.appcore import duty_cascade
    r = duty_cascade(1_000_000, RATES)
    t = r["table"].set_index("Item")["Amount (PKR)"]
    assert t["Customs duty"] == pytest.approx(200_000) and t["Regulatory duty on commercial used cars"] == pytest.approx(300_000)
    assert t["Sales tax"] == pytest.approx((1_000_000 + 200_000 + 20_000 + 80_000 + 300_000) * 0.18)          # on value plus duties
    top = 1_600_000 + t["Sales tax"]
    assert t["Vehicle levy"] == pytest.approx(top * 0.01) and t["Import income tax"] == pytest.approx(top * 0.05)
    assert r["taxes"] == pytest.approx(t.sum())


def test_duty_cascade_is_linear_in_the_customs_value():
    from carprice.appcore import duty_cascade, tax_per_unit_value
    assert duty_cascade(3_500_000, RATES)["taxes"] == pytest.approx(3_500_000 * tax_per_unit_value(RATES))


def test_duty_cascade_rejects_missing_and_negative_rates():
    from carprice.appcore import duty_cascade
    with pytest.raises(InputValidationError):
        duty_cascade(1000, {**RATES, "cd": None})
    with pytest.raises(InputValidationError):
        duty_cascade(1000, {**RATES, "st": -1})
    with pytest.raises(InputValidationError):
        duty_cascade(-1, RATES)


def test_additional_customs_duty_follows_the_customs_duty_slab():
    from carprice.appcore import acd_default_pct
    rule = {"slab20_pct": 2, "slab25_plus_pct": 4}
    assert [acd_default_pct(x, rule) for x in (None, 10, 20, 24, 25, 35)] == [0.0, 0.0, 2.0, 2.0, 4.0, 4.0]


def test_vehicle_levy_bands_and_excise_defaults():
    from carprice.appcore import fed_default_pct, nev_levy_pct
    levy = {"bands": [{"lt_cc": 1300, "pct": 1}, {"le_cc": 1800, "pct": 2}]}
    assert [nev_levy_pct(c, "Petrol", levy) for c in (660, 1299, 1300, 1800, 2000)] == [1.0, 1.0, 2.0, 2.0, 0.0]
    assert nev_levy_pct(1500, "Electric", levy) == 0.0 and nev_levy_pct(None, "Petrol", levy) == 0.0
    fed = [{"above_cc": 2000, "up_to_cc": 3000, "pct": 30}, {"above_cc": 3000, "pct": 40}]
    assert [fed_default_pct(c, fed) for c in (1800, 2000, 2001, 3000, 3500)] == [0.0, 0.0, 30.0, 30.0, 40.0]


# ---- overseas Pakistani scheme (fixed US$ table, up to 1,300 cc)
SCHEME = {"max_car_age_years": 3, "depreciation_pct_per_month": 1.0, "depreciation_cap_pct": 60,
          "engine_classes": [{"max_cc": 800, "usd": 4800}, {"max_cc": 1300, "usd": 13200}], "asian_makes": ["Toyota"]}


def test_used_import_age_allowance_counts_from_january_after_manufacture():
    from datetime import date

    from carprice.appcore import used_car_import
    r = used_car_import("Toyota", 1300, "Petrol", 2024, date(2026, 12, 13), SCHEME, 280.0)
    assert r["months"] == 23 and r["depreciation_pct"] == 23          # 1 Jan 2025 to 13 Dec 2026: 23 full months
    assert r["usd"] == pytest.approx(13200 * 0.77) and r["pkr"] == pytest.approx(13200 * 0.77 * 280)


def test_used_import_age_limit_is_exact_to_the_day():
    from datetime import date

    from carprice.appcore import used_car_import
    used_car_import("Toyota", 1000, "Petrol", 2023, date(2027, 1, 1), SCHEME, 280.0)            # a 2023 car may ship until 1 Jan 2027
    with pytest.raises(InputValidationError, match="01 January 2027"):
        used_car_import("Toyota", 1000, "Petrol", 2023, date(2027, 1, 2), SCHEME, 280.0)


@pytest.mark.parametrize("cc,fuel,year,text", [
    (1500, "Petrol", 2024, "771(I)/2023"), (2000, "Petrol", 2024, "771(I)/2023"), (None, "Petrol", 2024, "engine size"),
    (1300, "Electric", 2024, "Electric"), (1300, "Petrol", 2020, "had to ship by"), (1300, "Petrol", 2030, "before the model year")])
def test_used_import_refuses_what_the_table_does_not_cover(cc, fuel, year, text):
    from datetime import date

    from carprice.appcore import used_car_import
    with pytest.raises(InputValidationError) as e:
        used_car_import("Toyota", cc, fuel, year, date(2026, 12, 13), SCHEME, 280.0)
    assert text in " ".join(e.value.errors)


def test_used_import_warns_for_non_asian_make_and_does_not_apply_a_hybrid_discount():
    from datetime import date

    from carprice.appcore import used_car_import
    r = used_car_import("BMW", 1300, "Petrol", 2025, date(2026, 12, 13), SCHEME, 280.0)
    assert any("Asian" in w for w in r["warnings"])
    h = used_car_import("Toyota", 1300, "Hybrid", 2024, date(2026, 12, 13), SCHEME, 280.0)
    assert h["usd"] == pytest.approx(13200 * 0.77) and any("hybrid" in w.lower() for w in h["warnings"])


def test_shipped_duty_config_matches_the_primary_notifications():
    """Guards the figures that were checked against the official SROs on 13 Dec 2026."""
    from pathlib import Path

    import yaml
    c = yaml.safe_load((Path(__file__).resolve().parent.parent / "config" / "import_duties.yaml").read_text(encoding="utf-8"))
    assert [x["max_cc"] for x in c["overseas_scheme"]["engine_classes"]] == [800, 1000, 1300]        # S.R.O. 771(I)/2023 removed the rest
    assert [x["usd"] for x in c["overseas_scheme"]["engine_classes"]] == [4800, 6000, 13200]
    assert c["percent_routes"]["commercial_used_extra_rd_pct"] == 30                                  # S.R.O. 1065(I)/2026
    assert c["percent_routes"]["regulatory_duty_general_pct"] == 8 and c["percent_routes"]["regulatory_duty_special_pct"] == 20


# ---- break-even price abroad
def test_break_even_matches_the_landed_cost_it_was_derived_from():
    from carprice.appcore import break_even_abroad
    local, duty, other, fx = 5_000_000, 2_000_000, 100_000, 2.0
    ceiling = break_even_abroad(local, duty + other, 0, fx)
    assert ceiling * fx + duty + other == pytest.approx(local)             # landed cost equals the local price
    with_margin = break_even_abroad(local, duty + other, 10, fx)
    assert with_margin * fx + duty + other == pytest.approx(local * 0.9)


def test_break_even_with_percentage_duties_and_when_nothing_works():
    from carprice.appcore import break_even_abroad
    c = break_even_abroad(6_000_000, 200_000, 0, 1.0, cif_factor=1.5)      # landed = 1.5 x price + 200k
    assert c * 1.5 + 200_000 == pytest.approx(6_000_000)
    assert break_even_abroad(1_000_000, 3_000_000, 0, 1.0) == 0.0


@pytest.mark.parametrize("args", [(1e6, 0, 0, 0), (1e6, 0, 100, 1.0), (1e6, 0, -1, 1.0)])
def test_break_even_validates_inputs(args):
    from carprice.appcore import break_even_abroad
    with pytest.raises(InputValidationError):
        break_even_abroad(*args)


def test_no_common_model_is_priced_higher_at_150k_km_than_at_15k_km(A):
    """The mileage constraint is a product requirement: more kilometres never raise the estimate."""
    from carprice.sanity import run_sanity
    res = run_sanity()
    assert res["mileage"]["violations"] == 0, res["violations"]
    assert res["year"]["violations"] <= 0.02 * res["year"]["year_pairs_tested"], res["violations"]   # year is not constrained
