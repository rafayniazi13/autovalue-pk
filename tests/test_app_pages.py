"""Smoke tests: every page renders without an exception, also on edge inputs."""
from pathlib import Path

import pytest
from conftest import needs_app
from streamlit.testing.v1 import AppTest

VIEWS = Path(__file__).resolve().parent.parent / "app" / "views"
PAGES = ["estimator", "deal", "explorer", "depreciation", "compare", "importcost", "batch", "performance", "market_change", "about"]
pytestmark = needs_app


def run(page):
    at = AppTest.from_file(str(VIEWS / f"{page}.py"), default_timeout=60)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]


def test_estimator_rejects_out_of_range_mileage_gracefully():
    at = run("estimator")
    km = next(n for n in at.number_input if n.label == "Mileage (km)")
    km.set_value(480000).run()                 # implausible for a 2020 car
    assert not at.exception
    assert any("cannot realistically" in e.value for e in at.error)


def test_estimator_with_market_adjustment_and_90_level():
    at = AppTest.from_file(str(VIEWS / "estimator.py"), default_timeout=60)
    at.session_state["adj"], at.session_state["lvl"] = 1.5, 90
    at.run()
    assert not at.exception
    assert any("Market adjustment" in w.value for w in at.warning)


def test_estimator_switching_model_keeps_working():
    at = run("estimator")
    make = next(s for s in at.selectbox if s.label == "Make")
    make.select("Suzuki").run()
    assert not at.exception
    make = next(s for s in at.selectbox if s.label == "Make")
    make.select("Mercedes Benz").run()
    assert not at.exception


def test_deal_analyzer_extreme_asking_prices():
    at = run("deal")
    ask = at.number_input(key="deal_ask")
    for v in (50_000, 100_000_000):
        ask.set_value(v).run()
        assert not at.exception


def test_import_page_gives_a_break_even_price_with_no_input_beyond_the_car():
    at = run("importcost")
    assert not at.exception
    assert any("You can pay up to" in m.value for m in at.markdown)          # the plate with the ceiling abroad


def test_import_page_landed_cost_for_a_quote():
    at = run("importcost")
    at.number_input(key="imp_quote_JPY").set_value(1_500_000).run()
    assert not at.exception
    assert any(m.label == "Landed cost in Pakistan" for m in at.metric)


def test_import_page_works_for_another_country_and_currency():
    at = run("importcost")
    at.selectbox(key="imp_country").select("United Arab Emirates").run()
    assert not at.exception
    assert any("AED" in m.value for m in at.markdown)


def test_import_page_explains_a_car_the_scheme_does_not_cover():
    at = run("importcost")
    at.number_input(key=next(n.key for n in at.number_input if n.label == "Model year")).set_value(2015).run()
    assert not at.exception
    assert any("cannot be worked out" in e.value for e in at.error)          # older than three years: reason shown, page still renders


def test_import_page_commercial_route_has_no_age_limit_and_asks_for_two_rates():
    at = run("importcost")
    at.number_input(key=next(n.key for n in at.number_input if n.label == "Model year")).set_value(2015).run()
    at.radio(key="imp_mode").set_value("Commercial import of a used car (any age)").run()
    assert not at.exception and not any("cannot be worked out" in e.value for e in at.error)
    assert any("Upper limit" in m.value for m in at.markdown)                  # customs duty and income tax not entered yet
    at.number_input(key="imp_cd").set_value(20.0).run()
    at.number_input(key="imp_wht").set_value(5.0).run()
    assert not at.exception and any("You can pay up to" in m.value for m in at.markdown)


def test_import_page_new_car_route_with_a_quote():
    at = run("importcost")
    at.radio(key="imp_mode").set_value("New car (percentage duties)").run()
    at.number_input(key="imp_cd").set_value(25.0).run()
    at.number_input(key="imp_wht").set_value(6.0).run()
    at.number_input(key="imp_quote_JPY").set_value(2_000_000).run()
    assert not at.exception and any(m.label == "Landed cost in Pakistan" for m in at.metric)
