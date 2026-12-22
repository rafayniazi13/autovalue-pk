"""Nested evaluation: for each outer grouped fold, tune on the outer-training rows only, predict the
outer-test rows, and measure conformal coverage. Results are cached per (fold, model) so a crash
does not lose hours of work."""
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from carprice.cleaning import load_clean
from carprice.config import resolve
from carprice.conformal import ConformalIntervals, coverage_report
from carprice.evaluate import add_bands, listing_groups
from carprice.metrics import regression_metrics
from carprice.models import BASELINE_KEYS, BOOSTER_KEYS, MODEL_LABELS
from carprice.pipeline import build_pipeline, feature_columns
from carprice.tune import tune

ALPHAS = [0.2, 0.1]
MODES = ["global", "mondrian"]
TRIALS = {"random_forest": 8, "hist_gradient_boosting": 20, "xgboost": 20, "lightgbm": 20, "catboost": 20}
RF_TUNED = "random_forest_tuned"


def _name(key):
    return RF_TUNED if key == "random_forest" else key


def run_one(df, groups, cfg, fold, tr, te, key, tuned, trials):
    cols = feature_columns(cfg)
    train, test = df.iloc[tr], df.iloc[te]
    t0 = time.time()
    if tuned:
        params, oof, inner_mae = tune(key, train, groups[tr], cfg, trials[key])
    else:
        params, oof, inner_mae = None, None, None
    model = build_pipeline(key, cfg, params).fit(train[cols], train["Price"])
    pred = model.predict(test[cols])
    res = {"fold": fold, "model": _name(key) if tuned else key, "tuned": tuned, "params": params,
           "inner_mae": inner_mae, "seconds": round(time.time() - t0, 1),
           "metrics": regression_metrics(test["Price"], pred), "pred": pred, "te": te, "conformal": []}
    if tuned and key in BOOSTER_KEYS + ["random_forest"]:
        for mode in MODES:
            for alpha in ALPHAS:
                ci = ConformalIntervals(alpha, mode).fit(oof, train["Price"])
                lo, hi = ci.predict_interval(pred)
                row = {"mode": mode, "alpha": alpha, **coverage_report(test["Price"], lo, hi)}
                for band in cfg["bands"]["labels"]:
                    m = (add_bands(test["Price"], cfg) == band).values
                    row[f"cov_{band}"] = float(np.mean((test["Price"].values[m] >= lo[m]) & (test["Price"].values[m] <= hi[m]))) if m.sum() else np.nan
                res["conformal"].append(row)
    return res


def run_nested(cfg, trials=None):
    trials = trials or cfg.get("tuning", {}).get("trials") or TRIALS
    df = load_clean(cfg)
    groups = listing_groups(df)
    rep = resolve(cfg, "reports")
    cache = rep / "_nested_cache"
    cache.mkdir(parents=True, exist_ok=True)
    outer = list(GroupKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=cfg["seed"])
                 .split(np.arange(len(df)), groups=groups))
    jobs = [(k, False) for k in BASELINE_KEYS] + [(k, True) for k in trials]
    results = []
    for fold, (tr, te) in enumerate(outer):
        for key, tuned in jobs:
            f = cache / f"{fold}_{_name(key) if tuned else key}.pkl"
            if f.exists():
                results.append(pickle.loads(f.read_bytes()))
                continue
            r = run_one(df, groups, cfg, fold, tr, te, key, tuned, trials)
            f.write_bytes(pickle.dumps(r))
            results.append(r)
            print(f"fold {fold} {r['model']:24s} MAE {r['metrics']['MAE']:>9,.0f}  {r['seconds']:6.1f}s", flush=True)
    return df, results


def summarise(df, cfg, results):
    rep = resolve(cfg, "reports")
    rows, preds, conf = [], [], []
    for r in results:
        rows.append({"model": r["model"], "fold": r["fold"], "tuned": r["tuned"], "seconds": r["seconds"],
                     "params": json.dumps(r["params"]), **r["metrics"]})
        preds.append(pd.DataFrame({"model": r["model"], "fold": r["fold"], "row": r["te"], "pred": r["pred"]}))
        for c in r["conformal"]:
            conf.append({"model": r["model"], "fold": r["fold"], **c})
    folds, preds = pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
    conf = pd.DataFrame(conf)

    # blend: mean of log predictions of the 3 best single models by nested MAE (selection uses the same folds: slight optimism)
    single = folds.groupby("model")["MAE"].mean().sort_values()
    top3 = [m for m in single.index if m not in BASELINE_KEYS][:3]
    for fold in sorted(folds["fold"].unique()):
        sub = preds[(preds["fold"] == fold) & preds["model"].isin(top3)]
        piv = sub.pivot(index="row", columns="model", values="pred")
        p = np.expm1(np.log1p(piv).mean(axis=1))
        m = regression_metrics(df.loc[p.index, "Price"], p.values)
        folds = pd.concat([folds, pd.DataFrame([{"model": "blend_top3", "fold": fold, "tuned": True,
                                                  "seconds": 0, "params": json.dumps(top3), **m}])], ignore_index=True)
        preds = pd.concat([preds, pd.DataFrame({"model": "blend_top3", "fold": fold, "row": p.index, "pred": p.values})])

    metrics = ["MAE", "RMSE", "R2", "MAPE", "MedAPE", "Within10", "Within20", "RMSLE"]
    g = folds.groupby("model")[metrics]
    summary = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std")], axis=1)
    base = folds[folds["model"] == "random_forest"].set_index("fold")["MAE"]
    paired = []
    for m, sub in folds.groupby("model"):
        d = (sub.set_index("fold")["MAE"] - base).dropna()
        paired.append({"model": m, "MAE_diff_vs_RF_default": d.mean(), "diff_std": d.std(),
                       "folds_better_than_RF": int((d < 0).sum()), "folds": len(d)})
    summary = summary.join(pd.DataFrame(paired).set_index("model")).sort_values("MAE_mean")
    summary.insert(0, "label", [MODEL_LABELS.get(i, i) for i in summary.index])

    folds.to_csv(rep / "nested_folds.csv", index=False)
    summary.to_csv(rep / "nested_summary.csv")
    conf_sum = (conf.groupby(["model", "mode", "alpha"]).mean(numeric_only=True).drop(columns="fold").reset_index())
    conf.to_csv(rep / "conformal_folds.csv", index=False)
    conf_sum.to_csv(rep / "conformal_coverage.csv", index=False)

    # per-band / per-make segments of the best single model + blend
    best = next(i for i in summary.index if not i.startswith("blend"))   # best single model
    out = []
    from carprice.metrics import segment_table
    for mname in dict.fromkeys([best, cfg.get("deploy_model") or best, "blend_top3", "random_forest"]):
        p = preds[preds["model"] == mname]
        d = df.loc[p["row"].values]
        top = df["Make"].value_counts().head(8).index
        for kind, seg in [("band", add_bands(d["Price"], cfg)),
                          ("make", np.where(d["Make"].isin(top), d["Make"], "Other"))]:
            t = segment_table(d["Price"], p["pred"].values, seg).reset_index()
            t.insert(0, "kind", kind)
            t.insert(0, "model", mname)
            out.append(t)
    pd.concat(out).to_csv(rep / "nested_segments.csv", index=False)
    return summary, conf_sum, best


def run_phase2(cfg):
    df, results = run_nested(cfg)
    return summarise(df, cfg, results)
