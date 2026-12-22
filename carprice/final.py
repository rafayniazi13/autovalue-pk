"""Fit the deployable model on ALL rows.
Hyperparameters: tuned on all rows with grouped inner CV. Conformal intervals: calibrated on the
out-of-fold errors of that tuning run (every residual comes from a model that never saw the row)."""
import json
from datetime import date

import joblib
import pandas as pd

from carprice.cleaning import load_clean
from carprice.config import resolve
from carprice.conformal import ConformalIntervals
from carprice.evaluate import environment, listing_groups
from carprice.models import BASELINE_KEYS, MODEL_LABELS
from carprice.nested import ALPHAS, MODES, RF_TUNED
from carprice.pipeline import build_pipeline, feature_columns
from carprice.tune import tune

FINAL_TRIALS = 30


def pick_best(cfg):
    s = pd.read_csv(resolve(cfg, "reports") / "nested_summary.csv", index_col=0)
    s = s[~s.index.str.startswith("blend")]
    best = cfg.get("deploy_model") or s.index[0]      # a configured choice wins over the lowest mean error (see config)
    key = "random_forest" if best == RF_TUNED else best
    return best, key, best not in BASELINE_KEYS, s.loc[best]


def train_final(cfg, trials=FINAL_TRIALS):
    df = load_clean(cfg)
    name, key, tuned, row = pick_best(cfg)
    cols = feature_columns(cfg)
    if tuned:
        params, oof, cv_mae = tune(key, df, listing_groups(df), cfg, trials)
    else:
        raise RuntimeError("best nested model is an untuned baseline; extend train_final to compute OOF residuals")
    model = build_pipeline(key, cfg, params).fit(df[cols], df["Price"])
    conformal = {f"{m}_{int(a*100)}": ConformalIntervals(a, m).fit(oof, df["Price"]).to_dict()
                 for m in MODES for a in ALPHAS}
    models_dir = resolve(cfg, "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "final_model.pkl")
    meta = {
        "model": name, "label": MODEL_LABELS.get(key, key), "params": params, "monotone_constraints": cfg["features"].get("monotone"), "trained_on_rows": len(df),
        "trained_date": date.today().isoformat(), "inner_cv_mae": cv_mae, "feature_columns": cols,
        "nested_cv": {k: float(row[k]) for k in ["MAE_mean", "MAE_std", "R2_mean", "R2_std", "MedAPE_mean", "Within10_mean"]},
        "conformal": conformal, "data_period": cfg.get("dataset", {}).get("period", "PakWheels listings, Apr-Jun 2022 (97% May 2022)"),
        "environment": environment(),
    }
    with open(models_dir / "final_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
