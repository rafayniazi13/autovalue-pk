"""Honest evaluation: random AND grouped splits, repeated K-fold, per-segment errors, dedup sensitivity."""
import json
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

from carprice.cleaning import build_clean, load_clean
from carprice.config import resolve
from carprice.metrics import regression_metrics, segment_table
from carprice.pipeline import build_pipeline, feature_columns

MODEL_LABELS = {"linear_regression": "Linear Regression", "decision_tree": "Decision Tree",
                "random_forest": "Random Forest"}
GROUP_KEY = ["Make", "Car_Model", "Variant", "Year", "Mileage", "Engine_Capacity", "Registration", "City", "Color"]


def listing_groups(df):
    """Same-car fingerprint: listings that agree on all of GROUP_KEY are treated as one car.
    A reposted ad keeps these fields, so all its copies land on the same side of a grouped split.
    Conservative: distinct zero-km cars can share a group, which only makes the grouped test harder."""
    cols = [c for c in GROUP_KEY if c in df.columns]      # whichever identifying columns this dataset has
    key = df[cols].astype("string").fillna("?").agg("|".join, axis=1)
    return pd.factorize(key)[0]


def add_bands(y, cfg):
    b = cfg["bands"]
    return pd.cut(y, b["edges"], labels=b["labels"]).astype(str)


def fit_predict(key, cfg, df, tr, te):
    cols = feature_columns(cfg)
    model = build_pipeline(key, cfg)
    model.fit(df.iloc[tr][cols], df.iloc[tr]["Price"])
    return model.predict(df.iloc[te][cols])


def single_split(df, cfg, scheme):
    idx = np.arange(len(df))
    seed, ts = cfg["seed"], cfg["split"]["test_size"]
    if scheme == "random":
        return train_test_split(idx, test_size=ts, random_state=seed)
    groups = listing_groups(df)
    tr, te = next(GroupShuffleSplit(1, test_size=ts, random_state=seed).split(idx, groups=groups))
    return tr, te


def headline(df, cfg, scheme):
    """Single 80/20 split (the BASELINE_V1 protocol) for one scheme. Returns metrics and predictions."""
    tr, te = single_split(df, cfg, scheme)
    out, preds = {}, {}
    for key in cfg["models"]:
        p = fit_predict(key, cfg, df, tr, te)
        out[key] = regression_metrics(df.iloc[te]["Price"], p)
        preds[key] = p
    return out, preds, te, tr


def cv_iter(df, cfg, scheme):
    n, r, seed = cfg["cv"]["n_splits"], cfg["cv"]["n_repeats"], cfg["seed"]
    idx = np.arange(len(df))
    groups = listing_groups(df) if scheme == "grouped" else None
    for rep in range(r):
        if scheme == "random":
            sp = KFold(n, shuffle=True, random_state=seed + rep).split(idx)
        else:
            sp = GroupKFold(n, shuffle=True, random_state=seed + rep).split(idx, groups=groups)
        for fold, (tr, te) in enumerate(sp):
            yield rep, fold, tr, te


def repeated_cv(df, cfg, scheme, models=None):
    """Repeated K-fold. Returns per-fold metrics and pooled out-of-fold predictions per model."""
    rows, oof = [], {k: [] for k in (models or cfg["models"])}
    for rep, fold, tr, te in cv_iter(df, cfg, scheme):
        for key in list(oof):
            p = fit_predict(key, cfg, df, tr, te)
            m = regression_metrics(df.iloc[te]["Price"], p)
            rows.append({"scheme": scheme, "model": key, "repeat": rep, "fold": fold, **m})
            oof[key].append(pd.DataFrame({"row": te, "pred": p, "repeat": rep}))
    return pd.DataFrame(rows), {k: pd.concat(v) for k, v in oof.items()}


def summarize_cv(folds):
    g = folds.groupby(["scheme", "model"])
    metrics = ["MAE", "RMSE", "R2", "MAPE", "MedAPE", "Within10", "Within20", "RMSLE"]
    mean, std = g[metrics].mean().add_suffix("_mean"), g[metrics].std().add_suffix("_std")
    return pd.concat([mean, std], axis=1).reset_index()


def segments_from_oof(df, cfg, oof):
    """Per price band and per make (top 8 makes), pooled over all out-of-fold predictions."""
    top = df["Make"].value_counts().head(8).index
    out = []
    for key, o in oof.items():
        d = df.iloc[o["row"].values]
        for name, seg in [("band", add_bands(d["Price"], cfg)),
                          ("make", np.where(d["Make"].isin(top), d["Make"], "Other"))]:
            t = segment_table(d["Price"], o["pred"].values, seg).reset_index()
            t.insert(0, "kind", name)
            t.insert(0, "model", key)
            out.append(t)
    return pd.concat(out, ignore_index=True)


def baseline_comparison(cfg, head_random):
    rows = []
    for key, base in cfg["baseline_v1"].items():
        new = head_random[key]
        rows.append({"model": key,
                     "MAE_base": base["MAE"], "MAE_new": round(new["MAE"]),
                     "MAE_delta_%": round((new["MAE"] / base["MAE"] - 1) * 100, 2),
                     "RMSE_base": base["RMSE"], "RMSE_new": round(new["RMSE"]),
                     "R2_base": base["R2"], "R2_new": round(new["R2"], 4)})
    return pd.DataFrame(rows)


def dedup_sensitivity(raw, cfg):
    """Does the dedup choice change the picture? Random 5-fold vs grouped 5-fold with Random Forest."""
    rows = []
    small = {**cfg, "cv": {**cfg["cv"], "n_repeats": 1}}
    for mode in ["none", "exact", "feature_key"]:
        d, _ = build_clean(raw, cfg, dedup=mode)
        d = d.reset_index(drop=True)
        for scheme in ["random", "grouped"]:
            folds, _ = repeated_cv(d, small, scheme, models=["random_forest"])
            rows.append({"dedup": mode, "rows": len(d), "scheme": scheme,
                         "MAE": folds["MAE"].mean(), "R2": folds["R2"].mean(), "MedAPE": folds["MedAPE"].mean()})
    return pd.DataFrame(rows)


def environment():
    pk = ["scikit-learn", "pandas", "numpy", "scipy", "PyYAML"]
    return {"python": platform.python_version(), **{p: version(p) for p in pk}}


def run_evaluation(cfg, raw=None):
    t0 = time.time()
    df = load_clean(cfg)
    rep = resolve(cfg, "reports")
    rep.mkdir(parents=True, exist_ok=True)
    result = {"environment": environment(), "n_rows": len(df), "seed": cfg["seed"],
              "n_groups": len(set(listing_groups(df)))}

    head = {s: headline(df, cfg, s) for s in ["random", "grouped"]}
    result["headline_single_split"] = {s: head[s][0] for s in head}
    if cfg.get("baseline_v1"):
        result["baseline_comparison"] = baseline_comparison(cfg, head["random"][0]).to_dict("records")

    all_folds, all_seg = [], []
    for scheme in ["random", "grouped"]:
        folds, oof = repeated_cv(df, cfg, scheme)
        all_folds.append(folds)
        seg = segments_from_oof(df, cfg, oof)
        seg.insert(0, "scheme", scheme)
        all_seg.append(seg)
    folds = pd.concat(all_folds, ignore_index=True)
    summary = summarize_cv(folds)
    folds.to_csv(rep / "cv_folds.csv", index=False)
    summary.to_csv(rep / "cv_summary.csv", index=False)
    pd.concat(all_seg).to_csv(rep / "segments.csv", index=False)
    result["cv_summary"] = summary.to_dict("records")
    result["runtime_s"] = round(time.time() - t0, 1)
    with open(rep / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    return result, summary, head
