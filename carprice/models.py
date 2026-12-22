"""Model registry: default hyperparameters and Optuna search spaces.
Every model sits behind the same preprocessing Pipeline (one-hot + imputers), so differences in
results come from the learner, not from different feature handling."""

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

BASELINE_KEYS = ["linear_regression", "decision_tree", "random_forest"]
BOOSTER_KEYS = ["hist_gradient_boosting", "xgboost", "lightgbm", "catboost"]
TUNED_KEYS = ["random_forest"] + BOOSTER_KEYS      # RF is tuned too, so the comparison is fair
MODEL_LABELS = {
    "linear_regression": "Linear Regression", "decision_tree": "Decision Tree",
    "random_forest": "Random Forest", "hist_gradient_boosting": "HistGradientBoosting",
    "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
}

DEFAULTS = {
    "hist_gradient_boosting": {"learning_rate": 0.08, "max_iter": 400, "max_leaf_nodes": 31,
                               "min_samples_leaf": 20, "l2_regularization": 0.1},
    "xgboost": {"n_estimators": 400, "learning_rate": 0.08, "max_depth": 6, "min_child_weight": 3,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "lightgbm": {"n_estimators": 400, "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 20,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "catboost": {"iterations": 500, "learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0},
}


def make_estimator(key, params, seed):
    p = dict(params or {})
    if key == "linear_regression":
        return LinearRegression(**p)
    if key == "decision_tree":
        return DecisionTreeRegressor(random_state=seed, **p)
    if key == "random_forest":
        return RandomForestRegressor(n_jobs=-1, random_state=seed, **p)
    if key == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(random_state=seed, **p)
    if key == "xgboost":
        return XGBRegressor(tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0, **p)
    if key == "lightgbm":
        return LGBMRegressor(subsample_freq=1, n_jobs=-1, random_state=seed, verbose=-1, **p)
    if key == "catboost":
        return CatBoostRegressor(thread_count=-1, random_seed=seed, verbose=0,
                                 allow_writing_files=False, **p)
    raise KeyError(key)


def suggest(trial, key):
    """Optuna search space per model."""
    s = trial
    if key == "random_forest":
        return {"n_estimators": 300, "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 6),
                "max_features": s.suggest_float("max_features", 0.3, 1.0)}
    if key == "hist_gradient_boosting":
        return {"learning_rate": s.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "max_iter": s.suggest_int("max_iter", 200, 700),
                "max_leaf_nodes": s.suggest_int("max_leaf_nodes", 15, 127),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 5, 50),
                "l2_regularization": s.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    if key == "xgboost":
        return {"n_estimators": s.suggest_int("n_estimators", 200, 700),
                "learning_rate": s.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "max_depth": s.suggest_int("max_depth", 3, 10),
                "min_child_weight": s.suggest_int("min_child_weight", 1, 10),
                "subsample": s.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-2, 10, log=True)}
    if key == "lightgbm":
        return {"n_estimators": s.suggest_int("n_estimators", 200, 700),
                "learning_rate": s.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "num_leaves": s.suggest_int("num_leaves", 15, 127),
                "min_child_samples": s.suggest_int("min_child_samples", 5, 50),
                "subsample": s.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-2, 10, log=True)}
    if key == "catboost":
        return {"iterations": s.suggest_int("iterations", 200, 700),
                "learning_rate": s.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "depth": s.suggest_int("depth", 4, 10),
                "l2_leaf_reg": s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True)}
    raise KeyError(key)


def default_params(key, cfg):
    return cfg["models"].get(key) or DEFAULTS.get(key, {})



