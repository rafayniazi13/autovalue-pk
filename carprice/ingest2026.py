"""Loader for the Sep 2026 PakWheels dataset (Kaggle, Danish Javaid Meo, research/educational use).
Row-level rules only, exactly like the 2022 cleaner: nothing here estimates a statistic from the data."""
import numpy as np
import pandas as pd

FINAL_COLS = ["Make", "Car_Model", "Variant", "Year", "Mileage", "Engine_Capacity", "Transmission",
              "Engine_Type", "City", "Title", "Price"]


def clean_2026(raw, cfg):
    c = cfg["cleaning"]
    df = pd.DataFrame({
        "Make": raw["brand"].astype("string").str.strip(), "Car_Model": raw["model"].astype("string").str.strip(),
        "Variant": raw["variant"].astype("string").fillna("").str.strip(),
        "Year": raw["year"], "Mileage": raw["mileage_km"], "Engine_Capacity": raw["engine_cc"],
        "Transmission": raw["transmission"], "Engine_Type": raw["fuel_type"],
        "City": raw["city"].astype("string").str.strip(), "Title": raw["title"], "Price": raw["price_pkr"]})
    df = df.dropna(subset=["Price", "Year", "Make", "Car_Model"])
    df = df[(df["Price"] >= c["price_min"]) & (df["Price"] <= c["price_max"])]
    df = df[df["Year"].between(c["year_min"], c["year_max"])]
    df = df[df["Mileage"].isna() | (df["Mileage"] <= c["mileage_max"])]
    df.loc[~df["Engine_Capacity"].between(c["cc_min"], c["cc_max"]), "Engine_Capacity"] = np.nan
    df["Year"] = df["Year"].astype(int)
    return df[FINAL_COLS]
