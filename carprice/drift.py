"""Market drift between the May 2022 and Sep 2026 snapshots.

1. Cohort ratio (no model): median asking price of the same make, model and model year in 2026 divided by 2022.
   Caveat: cohorts mix trims, and a 2018 car is 4 years older in 2026 than in 2022, so this is the
   price of "a 2018 Corolla today versus the same listing in 2022", which is what a user wants to know.
2. Old model on new data: the deployed 2022 model predicts 2026 listings (model years up to 2022 only,
   because it has never seen newer ones). The ratio actual / predicted and its error show how stale it is.
Both use only data in the two files; no external price index is assumed."""
import json

import joblib
import numpy as np
import pandas as pd

from carprice.cleaning import load_clean
from carprice.config import load_config, resolve
from carprice.metrics import regression_metrics

# 2026 naming -> 2022 naming for the pairs whose names differ
ALIAS = {("Suzuki", "Wagon R"): ("Suzuki", "Wagon"), ("DFSK", "Glory"): ("Dfsk", "Glory")}
AGE_BINS = [0, 2005, 2012, 2017, 2020, 2022]
AGE_LABELS = ["<=2005", "2006-2012", "2013-2017", "2018-2020", "2021-2022"]


def harmonise(d26):
    d = d26.copy()
    keys = list(zip(d["Make"], d["Car_Model"]))
    new = [ALIAS.get(k, k) for k in keys]
    d["Make"], d["Car_Model"] = [k[0] for k in new], [k[1] for k in new]
    return d


def cohort_ratios(d22, d26, by, min_n):
    a = d22.groupby(by)["Price"].agg(n22="count", p22="median")
    b = d26[d26["Year"] <= 2022].groupby(by)["Price"].agg(n26="count", p26="median")
    j = a.join(b, how="inner")
    j = j[(j["n22"] >= min_n) & (j["n26"] >= min_n)].copy()
    j["ratio"] = j["p26"] / j["p22"]
    return j.reset_index()


def summarise_ratio(j):
    w = j["n26"] / j["n26"].sum()
    return {"cohorts": len(j), "listings_2026": int(j["n26"].sum()),
            "median_ratio": float(j["ratio"].median()),
            "weighted_geo_mean_ratio": float(np.exp((w * np.log(j["ratio"])).sum())),
            "p25_ratio": float(j["ratio"].quantile(.25)), "p75_ratio": float(j["ratio"].quantile(.75))}


def rules_2022(d22):
    """Per make/model defaults of the 2022 schema (usual assembly, body type and equipment), used to fill the
    features the 2026 file does not have when the old model is applied to 2026 listings."""
    models = {}
    for (make, model), g in d22.groupby(["Make", "Car_Model"]):
        items = pd.Series([x for f in g["Features"] for x in set(f.split("|")) if x]).value_counts()
        models[f"{make}|{model}"] = {
            "assembled_default": g["Assembled"].mode().iloc[0], "body_type_default": g["Body_Type"].mode().iloc[0],
            "typical_equipment": sorted(i for i, c in items.items() if c / len(g) >= 0.5)}
    return {"models": models, "registrations": sorted(d22["Registration"].dropna().unique())}


def old_model_on_new(d22, d26, cfg22):
    model = joblib.load(resolve(cfg22, "models") / "final_model.pkl")
    rules = rules_2022(d22)
    d = d26[(d26["Year"] <= 2022)].copy()
    d = d[[f"{m}|{c}" in rules["models"] for m, c in zip(d["Make"], d["Car_Model"])]].copy()
    spec = [rules["models"][f"{m}|{c}"] for m, c in zip(d["Make"], d["Car_Model"])]
    X = pd.DataFrame({
        "Make": d["Make"].values, "Car_Model": d["Car_Model"].values, "Transmission": d["Transmission"].values,
        "Engine_Type": d["Engine_Type"].values,
        "Registration": [c if c in rules["registrations"] else np.nan for c in d["City"]],
        "Assembled": [s["assembled_default"] for s in spec], "Body_Type": [s["body_type_default"] for s in spec],
        "Year": d["Year"].values, "Mileage": d["Mileage"].values, "Engine_Capacity": d["Engine_Capacity"].values,
        "Num_Features": [len(s["typical_equipment"]) for s in spec], "Is_Registered": 1,
        "Features": ["|".join(s["typical_equipment"]) for s in spec]})
    X = X[cfg22_columns(cfg22)]
    pred = model.predict(X)
    d = d.assign(pred_2022_model=pred, ratio=d["Price"] / pred)
    return d


def cfg22_columns(cfg22):
    from carprice.pipeline import feature_columns
    return feature_columns(cfg22)


def segment_table(d, cfg26):
    rows = []
    top = d["Make"].value_counts().head(8).index
    segs = {"overall": pd.Series("all", index=d.index),
            "age": pd.cut(d["Year"], AGE_BINS, labels=AGE_LABELS).astype(str),
            "make": d["Make"].where(d["Make"].isin(top), "Other"),
            "transmission": d["Transmission"].astype(str),
            "price band": pd.cut(d["Price"], cfg26["bands"]["edges"], labels=cfg26["bands"]["labels"]).astype(str)}
    for kind, s in segs.items():
        for name, g in d.groupby(s):
            m = regression_metrics(g["Price"], g["pred_2022_model"])
            rows.append({"kind": kind, "segment": name, "n": len(g), "median_ratio": float(g["ratio"].median()),
                         "MAE": m["MAE"], "MedAPE": m["MedAPE"]})
    return pd.DataFrame(rows)


def run_drift():
    cfg22, cfg26 = load_config(), load_config("config/config_2026.yaml")
    d22, d26 = load_clean(cfg22), harmonise(load_clean(cfg26))
    out = resolve(cfg26, "reports")
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    coarse = cohort_ratios(d22, d26, ["Make", "Car_Model", "Year"], 10)
    fine = cohort_ratios(d22, d26, ["Make", "Car_Model", "Year", "Transmission"], 8)
    res["cohort_coarse"], res["cohort_fine"] = summarise_ratio(coarse), summarise_ratio(fine)
    coarse["age"] = pd.cut(coarse["Year"], AGE_BINS, labels=AGE_LABELS).astype(str)
    by_age = coarse.groupby("age").apply(
        lambda g: pd.Series({"cohorts": len(g), "listings_2026": g["n26"].sum(),
                             "median_ratio": g["ratio"].median()}), include_groups=False).reindex(AGE_LABELS)
    by_make = coarse.groupby("Make").apply(
        lambda g: pd.Series({"cohorts": len(g), "listings_2026": g["n26"].sum(), "median_ratio": g["ratio"].median()}),
        include_groups=False)
    by_make = by_make[by_make["listings_2026"] >= 100].sort_values("listings_2026", ascending=False)
    by_age.to_csv(out / "drift_cohort_by_age.csv")
    by_make.to_csv(out / "drift_cohort_by_make.csv")
    coarse.to_csv(out / "drift_cohorts.csv", index=False)

    d = old_model_on_new(d22, d26, cfg22)
    m = regression_metrics(d["Price"], d["pred_2022_model"])
    res["old_model_on_2026"] = {"n_rows": len(d), "median_ratio_actual_over_pred": float(d["ratio"].median()),
                                "share_underpredicted": float((d["ratio"] > 1).mean()), **m}
    seg = segment_table(d, cfg26)
    seg.to_csv(out / "drift_old_model_segments.csv", index=False)
    res["old_model_2022_reference"] = {"note": "same model, grouped 5-fold CV on its own 2022 data",
                                       "MedAPE": 5.72, "MAE": 306130}
    with open(out / "drift.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    plot_drift(out, by_age, by_make, seg)
    return res, by_age, by_make, seg


def plot_drift(out, by_age, by_make, seg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(by_age.index, by_age["median_ratio"], color="#0F766E")
    ax[0].axhline(1, color="k", lw=0.7)
    ax[0].set_title("Median price ratio 2026 / 2022\n(same make, model and model year)")
    ax[0].set_ylabel("ratio")
    ax[0].tick_params(axis="x", rotation=20)
    m = by_make.head(8)
    ax[1].barh(m.index[::-1], m["median_ratio"][::-1], color="#134E5E")
    ax[1].axvline(1, color="k", lw=0.7)
    ax[1].set_title("By make (cohort median ratio)")
    fig.tight_layout()
    fig.savefig(out / "drift_ratio.png", dpi=170)
    plt.close(fig)
    a = seg[seg["kind"] == "age"].set_index("segment").reindex(AGE_LABELS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(a.index, a["median_ratio"], color="#B42318")
    ax.axhline(1, color="k", lw=0.7)
    ax.set_title("2022 model on 2026 listings:\nactual price / predicted price (median)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out / "drift_old_model_ratio.png", dpi=170)
    plt.close(fig)
