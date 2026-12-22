"""Optuna tuning with grouped inner CV. The caller passes ONLY training rows, so tuning never sees test data."""
import warnings

import numpy as np
import optuna
from sklearn.model_selection import GroupKFold

from carprice.metrics import regression_metrics
from carprice.models import suggest
from carprice.pipeline import build_pipeline, feature_columns

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def tune(key, train_df, groups, cfg, n_trials, n_inner=3, seed=None):
    """Minimise mean MAE (PKR) over grouped inner folds. Returns (best_params, oof_prediction, best_mae).
    oof_prediction holds, for every training row, the prediction of a model that never saw that row.
    It is stored per trial so the best trial's out-of-fold errors can be reused for conformal intervals."""
    seed = cfg["seed"] if seed is None else seed
    cols = feature_columns(cfg)
    X, y = train_df[cols].reset_index(drop=True), train_df["Price"].reset_index(drop=True)
    folds = list(GroupKFold(n_inner, shuffle=True, random_state=seed).split(X, groups=groups))

    def objective(trial):
        params = suggest(trial, key)
        oof, maes = np.zeros(len(X)), []
        for tr, te in folds:
            m = build_pipeline(key, cfg, params).fit(X.iloc[tr], y.iloc[tr])
            oof[te] = m.predict(X.iloc[te])
            maes.append(regression_metrics(y.iloc[te], oof[te])["MAE"])
        trial.set_user_attr("oof", oof)
        return float(np.mean(maes))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    params = suggest(optuna.trial.FixedTrial(best.params), key)
    return params, best.user_attrs["oof"], float(best.value)
