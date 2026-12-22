"""Explainability: grouped SHAP (global + per prediction), fold-wise permutation importance, and a
comparison with the impurity importance used in BASELINE_V1.

SHAP values come from the model's exact TreeSHAP (CatBoost or XGBoost) on the preprocessed matrix and are in ln(1+price)
units, so a contribution of +0.10 means roughly +10% on the price. One-hot columns are summed back to
the original feature (all 'Make_*' columns become 'Make'), because SHAP values are additive.
SHAP explains what the MODEL does, not what causes prices: correlated features (Year, Mileage) share credit.
"""
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from carprice.cleaning import load_clean
from carprice.config import resolve
from carprice.evaluate import listing_groups
from carprice.pipeline import build_pipeline, feature_columns

LABELS = {"Car_Model": "Model", "Engine_Capacity": "Engine size", "Engine_Type": "Fuel type",
          "Body_Type": "Body type", "Num_Features": "Number of features", "Is_Registered": "Registered",
          "Features": "Equipment flags", "Variant": "Variant words", "City": "City", "Registration": "Registration city", "Assembled": "Assembly"}


def label(name):
    return LABELS.get(name, name)


def parts(model):
    """(prep, estimator) of a fitted TransformedTargetRegressor(Pipeline(prep, model))."""
    pipe = model.regressor_
    return pipe.named_steps["prep"], pipe.named_steps["model"]


def group_of(name, cat_cols):
    prefix, rest = name.split("__", 1)
    if prefix == "cat":
        for c in sorted(cat_cols, key=len, reverse=True):
            if rest.startswith(c + "_"):
                return c
    if prefix == "equip":
        return "Features"
    if prefix == "variant":
        return "Variant"
    return rest


def grouped_shap(model, X, cfg):
    """Returns (phi, base) with phi a DataFrame (rows x original features) in ln(1+price) units.
    base + phi.sum(axis=1) equals the model's ln(1+price) prediction."""
    prep, est = parts(model)
    Xt = prep.transform(X)
    if isinstance(est, CatBoostRegressor):
        raw = est.get_feature_importance(Pool(Xt), type="ShapValues")  # [n, n_features + 1]
    else:                                                               # XGBoost: exact TreeSHAP too, bias in the last column
        raw = est.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    names = prep.get_feature_names_out()
    groups = [group_of(n, cfg["features"]["categorical"]) for n in names]
    phi = pd.DataFrame(raw[:, :-1], columns=names).T.groupby(groups).sum().T
    phi.index = X.index
    return phi, float(raw[0, -1])


def explain_prediction(model, row, cfg, top=8):
    """Explain one car (one-row DataFrame). Returns a dict ready for the app.
    Steps are ordered by absolute effect; PKR deltas are sequential, so they sum exactly to the prediction."""
    phi, base = grouped_shap(model, row, cfg)
    p = phi.iloc[0].sort_values(key=np.abs, ascending=False)
    pred = float(model.predict(row)[0])
    price_base, run, steps = float(np.expm1(base)), base, []
    prev = price_base
    for f, v in p.items():
        run += v
        cur = float(np.expm1(run))
        steps.append({"feature": label(f), "value": _show(row.iloc[0], f),
                      "effect_pct": float((np.exp(v) - 1) * 100), "effect_pkr": cur - prev})
        prev = cur
    head, tail = steps[:top], steps[top:]
    if tail:
        head.append({"feature": "All other features", "value": "", "effect_pct": float(np.exp(sum(
            np.log1p(s["effect_pct"] / 100) for s in tail)) * 100 - 100),
            "effect_pkr": float(sum(s["effect_pkr"] for s in tail))})
    return {"base_price": price_base, "prediction": pred, "steps": head}


def _show(r, f):
    if f == "Features":
        return f'{len(r["Features"].split("|")) if r["Features"] else 0} listed'
    v = r[f]
    if f == "Variant":
        return str(v) or "not given"
    if f == "Year":
        return str(int(v))
    return f"{v:,.0f}" if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) else str(v)


def permutation_by_fold(cfg, n_repeats=5):
    """Permutation importance on the held-out outer folds: each fold's model (the deployed one) uses the parameters
    tuned on that fold's training rows (reports/nested_folds.csv). Increase in MAE (PKR) when a column is shuffled."""
    df = load_clean(cfg)
    cols = feature_columns(cfg)
    folds = pd.read_csv(resolve(cfg, "reports") / "nested_folds.csv")
    key = cfg.get("deploy_model", "catboost")
    folds = folds[folds["model"] == key].set_index("fold")
    outer = GroupKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=cfg["seed"]).split(
        np.arange(len(df)), groups=listing_groups(df))
    rows = []
    for fold, (tr, te) in enumerate(outer):
        params = json.loads(folds.loc[fold, "params"])
        m = build_pipeline(key, cfg, params).fit(df.iloc[tr][cols], df.iloc[tr]["Price"])
        pi = permutation_importance(m, df.iloc[te][cols], df.iloc[te]["Price"], n_repeats=n_repeats,
                                    scoring="neg_mean_absolute_error", random_state=cfg["seed"], n_jobs=1)
        rows.append(pd.Series(pi.importances_mean, index=cols, name=fold))
    return pd.DataFrame(rows)


def rf_impurity(cfg):
    """Impurity importance of the default Random Forest (the BASELINE_V1 view), summed per original feature."""
    df = load_clean(cfg)
    cols = feature_columns(cfg)
    m = build_pipeline("random_forest", cfg).fit(df[cols], df["Price"])
    prep, est = parts(m)
    groups = [group_of(n, cfg["features"]["categorical"]) for n in prep.get_feature_names_out()]
    return pd.Series(est.feature_importances_).groupby(groups).sum()


def run_explain(cfg, sample=3000):
    rep = resolve(cfg, "reports")
    df = load_clean(cfg)
    cols = feature_columns(cfg)
    model = joblib.load(resolve(cfg, "models") / "final_model.pkl")
    X = df[cols].sample(min(sample, len(df)), random_state=cfg["seed"])
    phi, _ = grouped_shap(model, X, cfg)

    perm = permutation_by_fold(cfg)
    imp = pd.DataFrame({
        "shap_mean_abs_pct": (np.exp(phi.abs().mean()) - 1) * 100,
        "perm_mae_increase": perm.mean(), "perm_std_over_folds": perm.std(),
        "rf_impurity": rf_impurity(cfg)})
    imp["rank_shap"] = imp["shap_mean_abs_pct"].rank(ascending=False).astype(int)
    imp["rank_perm"] = imp["perm_mae_increase"].rank(ascending=False).astype(int)
    imp["rank_rf_impurity"] = imp["rf_impurity"].rank(ascending=False).astype(int)
    imp.index = [label(i) for i in imp.index]
    imp = imp.sort_values("perm_mae_increase", ascending=False)
    imp.to_csv(rep / "importance.csv")

    sample_row = X.iloc[[0]]
    with open(rep / "explain_example.json", "w", encoding="utf-8") as f:
        json.dump({"input": {k: (v.item() if hasattr(v, "item") else v) for k, v in sample_row.iloc[0].items()},
                   **explain_prediction(model, sample_row, cfg)}, f, indent=2, default=str)
    plot_all(cfg, phi, X, imp, perm, model)
    return imp


def plot_all(cfg, phi, X, imp, perm, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    out = resolve(cfg, "reports") / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # 1. global SHAP bar (average effect size in % of price)
    s = imp["shap_mean_abs_pct"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(s.index, s.values, color="#0F766E")
    ax.set_xlabel("Average absolute effect on price (%)  [mean |SHAP|]")
    ax.set_title(f"What moves the price ({cfg.get('deploy_model', 'catboost')}, SHAP)")
    fig.tight_layout()
    fig.savefig(out / "p3_shap_global.png", dpi=170)
    plt.close(fig)

    # 2. beeswarm for numeric features
    num = [c for c in cfg["features"]["numeric"] + cfg["features"]["binary"] if c in phi.columns]
    shap.summary_plot(phi[num].values, X[num].astype(float), feature_names=[label(c) for c in num],
                      show=False, plot_size=(7, 4))
    plt.title("SHAP values: numeric features (colour = feature value)")
    plt.tight_layout()
    plt.savefig(out / "p3_shap_beeswarm.png", dpi=170)
    plt.close()

    # 3. permutation importance with error bars
    p = imp["perm_mae_increase"].sort_values()
    e = imp.loc[p.index, "perm_std_over_folds"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(p.index, p.values / 1e3, xerr=e.values / 1e3, color="#134E5E", ecolor="#999")
    ax.set_xlabel("Increase in MAE when the column is shuffled (thousand PKR), mean +/- std over 5 folds")
    ax.set_title("Permutation importance on held-out folds")
    fig.tight_layout()
    fig.savefig(out / "p3_permutation.png", dpi=170)
    plt.close(fig)

    # 4. depreciation-style dependence: effect of year and mileage
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for a, c in zip(axs, ["Year", "Mileage"]):
        a.scatter(X[c], (np.exp(phi[c]) - 1) * 100, s=4, alpha=0.3, color="#0F766E")
        a.set_xlabel(c)
        a.set_ylabel("Effect on price (%)")
        a.axhline(0, color="k", lw=0.6)
    axs[0].set_title("Model-year effect")
    axs[1].set_title("Mileage effect (given the other features)")
    fig.tight_layout()
    fig.savefig(out / "p3_dependence_year_mileage.png", dpi=170)
    plt.close(fig)

    # 5. example waterfall (PKR)
    ex = explain_prediction(model, X.iloc[[0]], cfg)
    steps = ex["steps"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    run = ex["base_price"]
    for i, st in enumerate(steps):
        ax.barh(i, st["effect_pkr"] / 1e6, left=run / 1e6, color="#0F766E" if st["effect_pkr"] >= 0 else "#B42318")
        run += st["effect_pkr"]
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([f'{s["feature"]} {s["value"]}'.strip() for s in steps])
    ax.invert_yaxis()
    ax.set_xlabel("Price (million PKR)")
    ax.set_title(f'Example: base {ex["base_price"]/1e6:.2f}M -> prediction {ex["prediction"]/1e6:.2f}M')
    fig.tight_layout()
    fig.savefig(out / "p3_example_waterfall.png", dpi=170)
    plt.close(fig)
