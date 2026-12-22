"""One sklearn Pipeline per model. Every fitted step (imputers, scaler, encoder, equipment list,
log-target transform, the model itself) is inside it, so cross-validation refits all of them
on the training fold only."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from carprice.features import EquipmentFlags, VariantTokens
from carprice.models import default_params, make_estimator


def feature_columns(cfg):
    f = cfg["features"]
    cols = f["categorical"] + f["numeric"] + f["binary"]
    eq, var = f.get("equipment_column", "Features"), f.get("variant_column")
    return cols + ([eq] if eq else []) + ([var] if var else [])


def build_preprocessor(cfg):
    f = cfg["features"]
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             min_frequency=f["min_frequency"], sparse_output=False))])
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    parts = [("cat", cat, f["categorical"]), ("num", num, f["numeric"])]
    if f.get("numeric_first"):
        parts.reverse()                      # num, cat: numeric columns get fixed positions 0..k-1
    if f["binary"]:
        parts.append(("bin", "passthrough", f["binary"]))
    if f.get("equipment_column", "Features"):
        parts.append(("equip", EquipmentFlags(top_k=f["equipment_top_k"]), [f.get("equipment_column", "Features")]))
    if f.get("variant_column"):
        parts.append(("variant", VariantTokens(top_k=f.get("variant_top_k", 60)), [f["variant_column"]]))
    return ColumnTransformer(parts)


def monotone_constraints(cfg, key):
    """Constraint in the form the engine wants, or None. A string, because scikit-learn's clone rejects a dict.
    Needs numeric_first so the positions are known before fitting. A tuple lists one sign per leading column; the
    remaining columns are unconstrained."""
    f = cfg["features"]
    if not f.get("monotone") or key not in f.get("monotone_models", []):
        return None
    if not f.get("numeric_first"):
        raise ValueError("monotone constraints need features.numeric_first: true")
    signs = {f["numeric"].index(name): int(sign) for name, sign in f["monotone"].items()}
    if key == "catboost":
        return ",".join(f"{i}:{s}" for i, s in signs.items())
    if key == "xgboost":
        return "(" + ",".join(str(signs.get(i, 0)) for i in range(max(signs) + 1)) + ")"
    raise ValueError(f"no monotone support wired for {key}")


def build_pipeline(key, cfg, params=None):
    """params overrides the config defaults (used by the tuner)."""
    params = dict(params if params is not None else default_params(key, cfg))
    mono = monotone_constraints(cfg, key)
    if mono:
        params["monotone_constraints"] = mono
    est = make_estimator(key, params, cfg["seed"])
    pipe = Pipeline([("prep", build_preprocessor(cfg)), ("model", est)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
