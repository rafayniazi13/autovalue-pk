"""Raw PakWheels CSV -> tidy frame.

LEAKAGE RULE: everything here is row-level (fixed thresholds from config). Nothing is estimated from
the data, so cleaning can run before the train/test split. Missing values are LEFT as NaN and are
imputed later inside the sklearn Pipeline, using training data only.
Dedup is a set operation (it removes repeated rows, it estimates nothing) and is the one step that
looks across rows; its effect is measured separately (see evaluate.dedup_sensitivity).
"""
import numpy as np
import pandas as pd

from carprice.parsing import parse_digits, parse_price, split_name, unwrap

FINAL_COLS = ["Make", "Car_Model", "Year", "Mileage", "Engine_Capacity", "Transmission",
              "Engine_Type", "Registration", "Is_Registered", "Assembled", "Color",
              "Body_Type", "Num_Features", "Features", "NAME", "Price"]
FEATURE_SEP = "|"


def clean_rows(raw, cfg):
    """Row-level cleaning, no dedup. Output depends on each row alone (tested in tests/test_leakage.py)."""
    c = cfg["cleaning"]
    df = raw.rename(columns={"Engine Type": "Engine_Type", "Engine Capacity": "Engine_Capacity",
                             "Body type": "Body_Type"}).copy()
    for col in [x for x in df.columns if x not in ("S.No", "NAME", "Price")]:
        df[col] = df[col].apply(unwrap)

    # rows shifted by the scraper ('local' in the wrong columns)
    bad = (df["Transmission"].str.lower().eq("local")
           | df["Engine_Type"].str.lower().eq("local")
           | df["Registration"].str.lower().eq("local"))
    df = df[~bad].copy()
    df["Assembled"] = df["Assembled"].str.capitalize()
    for col in ["Color", "Body_Type"]:
        df.loc[df[col].str.lower().eq("local"), col] = np.nan

    df["Price"] = df["Price"].apply(parse_price)
    df["Mileage"] = df["Mileage"].apply(parse_digits)
    df["Engine_Capacity"] = df["Engine_Capacity"].apply(parse_digits)
    year_col = pd.to_numeric(df["Model"], errors="coerce")
    year_name = pd.to_numeric(df["NAME"].str.extract(r"(\d{4})\s*$")[0], errors="coerce")
    df["Year"] = year_col.fillna(year_name)

    parts = df["NAME"].apply(split_name)
    df["Make"] = [p[0] for p in parts]
    df["Car_Model"] = [p[1] for p in parts]
    df["Is_Registered"] = (df["Registration"] != "Un-Registered").astype(int)

    feat_cols = [x for x in df.columns if x.startswith("Feature_")]
    feats = df[feat_cols].replace(r"(?i)^local$", np.nan, regex=True)
    df["Num_Features"] = feats.notna().sum(axis=1)
    df["Features"] = feats.apply(lambda r: FEATURE_SEP.join(sorted(set(r.dropna()))), axis=1)

    df = df.dropna(subset=["Price", "Year", "Make", "Car_Model"])
    df = df[(df["Price"] >= c["price_min"]) & (df["Price"] <= c["price_max"])]
    df = df[df["Year"].between(c["year_min"], c["year_max"])]
    df = df[df["Mileage"].isna() | (df["Mileage"] <= c["mileage_max"])]
    df.loc[~df["Engine_Capacity"].between(c["cc_min"], c["cc_max"]), "Engine_Capacity"] = np.nan
    for col in ["Color", "Body_Type"]:
        df[col] = df[col].fillna("Unknown")          # constant token, not an estimate
    df["Year"] = df["Year"].astype(int)
    return df[FINAL_COLS]


def drop_duplicates(df, mode):
    """none: keep all. exact: drop rows identical in every column except NAME.
    feature_key: also drop rows identical in all model inputs + price (ignores Color/NAME)."""
    if mode == "none":
        return df
    ignore = ("NAME", "Title")
    if mode == "exact":
        return df.drop_duplicates(subset=[c for c in df.columns if c not in ignore])
    if mode == "feature_key":
        return df.drop_duplicates(subset=[c for c in df.columns if c not in (*ignore, "Color")])
    raise ValueError(f"unknown dedup mode: {mode}")


def build_clean(raw, cfg, dedup=None):
    df = clean_rows(raw, cfg)
    n_before = len(df)
    df = drop_duplicates(df, dedup or cfg["cleaning"]["dedup"])
    return df, {"rows_after_row_rules": n_before, "rows_after_dedup": len(df)}


def build_dataset(cfg, dedup=None):
    """Raw file named in cfg['paths']['raw'] -> clean frame, for either dataset profile."""
    from carprice.config import resolve as _resolve
    raw = pd.read_csv(_resolve(cfg, "raw"))
    if cfg.get("dataset", {}).get("kind") == "pakwheels_2026":
        from carprice.ingest2026 import clean_2026
        df = clean_2026(raw, cfg)
        n = len(df)
        df = drop_duplicates(df, dedup or cfg["cleaning"]["dedup"])
        return df, {"rows_raw": len(raw), "rows_after_row_rules": n, "rows_after_dedup": len(df)}
    df, info = build_clean(raw, cfg, dedup)
    return df, {"rows_raw": len(raw), **info}


def load_clean(cfg):
    from carprice.config import resolve
    df = pd.read_csv(resolve(cfg, "processed"), keep_default_na=True)
    for col in ("Features", "Variant"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df.reset_index(drop=True)
