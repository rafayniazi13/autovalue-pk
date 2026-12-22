import numpy as np
import pandas as pd
import pytest

from carprice.parsing import parse_digits, parse_price, split_name, unwrap


@pytest.mark.parametrize("raw,exp", [("PKR 27.95 lacs", 2795000), ("PKR 1.25 crore", 12500000),
                                     ("PKR 1,250,000", 1250000), ("PKR 35 lakh", 3500000)])
def test_parse_price(raw, exp):
    assert parse_price(raw) == pytest.approx(exp)


def test_parse_price_garbage():
    assert np.isnan(parse_price("call for price"))


def test_unwrap_and_digits():
    assert unwrap("['2018']") == "2018"
    assert pd.isna(unwrap("[]")) and pd.isna(unwrap(np.nan))
    assert parse_digits("35,218 km") == 35218
    assert np.isnan(parse_digits(np.nan))


@pytest.mark.parametrize("name,exp", [
    ("Honda City 1.3 i-VTEC Prosmatec 2018", ("Honda", "City")),
    ("Toyota Land Cruiser VX 2010", ("Toyota", "Land Cruiser")),
    ("Mercedes Benz E Class E200 2015", ("Mercedes Benz", "E Class")),
    ("KIA Sportage Alpha 2021", ("KIA", "Sportage")),
    ("Suzuki Alto VXR 2009", ("Suzuki", "Alto")),
])
def test_split_name(name, exp):
    assert split_name(name) == exp


def test_split_name_make_only():
    mk, md = split_name("Toyota 2010")
    assert mk == "Toyota" and pd.isna(md)
