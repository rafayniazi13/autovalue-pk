import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def regression_metrics(y, p):
    """All metrics on the PKR scale except RMSLE. APE-based metrics are in percent."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0, None)
    err = p - y
    ape = np.abs(err) / y
    mse = float(np.mean(err ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))), "MSE": mse, "RMSE": mse ** 0.5,
        "R2": float(r2_score(y, p)),
        "MAPE": float(ape.mean() * 100), "MedAPE": float(np.median(ape) * 100),
        "Within10": float((ape <= 0.10).mean() * 100), "Within20": float((ape <= 0.20).mean() * 100),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))),
    }


def segment_table(y, p, segments):
    """Metrics per segment label (price band, make, ...). `segments` aligns with y."""
    y, p, seg = np.asarray(y, float), np.asarray(p, float), pd.Series(np.asarray(segments).astype(str))
    rows = []
    for name in pd.unique(seg):
        m = (seg == name).values
        r = regression_metrics(y[m], p[m])
        r.update({"segment": name, "n": int(m.sum())})
        rows.append(r)
    return pd.DataFrame(rows).set_index("segment")
