"""Score the deployed model on a small hand-collected set of current listings (kept out of training).
Columns: make, model, year, mileage_km, engine_cc, fuel, transmission, city, price_pkr, (optional) variant, listing_date."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carprice.appcore import batch_predict, load_assets
from carprice.config import resolve
from carprice.metrics import regression_metrics

RENAME = {"mileage_km": "mileage", "engine_cc": "engine_capacity", "fuel": "engine_type"}


def run_manual_check(path, level=80, out_dir=None):
    a = load_assets()
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    if "price_pkr" not in raw.columns:
        raise ValueError("The file needs a price_pkr column with the asking price you saw.")
    out, summary = batch_predict(raw.rename(columns=RENAME), a, level=level)
    ok = out[out["estimated_price"].notna()].copy()
    res = {"rows": summary["rows"], "priced": summary["priced"], "rejected": summary["errors"], "interval_level": level}
    if len(ok):
        y, p = ok["price_pkr"].astype(float).values, ok["estimated_price"].values
        res.update(regression_metrics(y, p))
        res["median_ratio_actual_over_pred"] = float(np.median(y / p))
        res["interval_coverage_pct"] = float(np.mean((y >= ok["low"].values) & (y <= ok["high"].values)) * 100)
    rep = Path(out_dir) if out_dir else resolve(a.cfg, "reports")
    rep.mkdir(parents=True, exist_ok=True)
    out.to_csv(rep / "manual_check_predictions.csv", index=False)
    with open(rep / "manual_check.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    return res, out
