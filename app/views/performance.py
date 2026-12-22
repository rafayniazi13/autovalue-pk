from pathlib import Path

import pandas as pd
import streamlit as st
import ui

R = Path(ui.ROOT) / "reports" / "sep2026"
ui.page_header("Model Performance", "Honest numbers from saved outputs. Every figure on this page is read from files in `reports/`.", note=False)

meta = ui.assets().meta
st.markdown(f"**Deployed model:** {meta['label']} trained on {meta['trained_on_rows']:,} listings "
            f"({meta['data_period']}). Parameters: `{meta['params']}`.")

n = meta["nested_cv"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("MAE (nested CV)", f"{n['MAE_mean'] / 1e3:,.0f}k PKR", f"std {n['MAE_std'] / 1e3:,.0f}k", delta_color="off")
k2.metric("R2", f"{n['R2_mean']:.3f}")
k3.metric("Median error", f"{n['MedAPE_mean']:.1f}%")
k4.metric("Within +/-10%", f"{n['Within10_mean']:.0f}% of cars")
st.caption("Nested, grouped 5-fold cross-validation: hyperparameters were tuned inside each training fold, and reposted ads "
           "never sit on both sides of a split. Std is the spread across folds.")


def show_csv(title, name, cols=None, fmt=None, note=None):
    p = R / name
    if not p.exists():
        st.info(f"{name} not found. Run `.\\run.ps1 full` to generate it.")
        return None
    d = pd.read_csv(p)
    st.subheader(title)
    st.dataframe(d[cols] if cols else d, hide_index=True, width="stretch", column_config=fmt)
    if note:
        st.caption(note)
    return d


tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Errors by segment", "Uncertainty", "What drives price"])
with tab1:
    p = R / "nested_summary.csv"
    if p.exists():
        d = pd.read_csv(p).rename(columns={"model": "key"})
        d = d[["label", "MAE_mean", "MAE_std", "R2_mean", "MedAPE_mean", "Within10_mean", "MAE_diff_vs_RF_default", "folds_better_than_RF"]]
        d.columns = ["Model", "MAE", "MAE std", "R2", "Median APE %", "Within 10% (%)", "MAE vs default RF", "Folds better than RF"]
        d["Model"] = d["Model"].replace({"random_forest_tuned": "Random Forest (tuned)", "Random Forest": "Random Forest (default)",
                                         "blend_top3": "Blend of top 3"})
        for c in ["MAE", "MAE std", "MAE vs default RF"]:
            d[c] = d[c].round(0).astype(int)
        st.dataframe(d.round(3), hide_index=True, width="stretch")
        st.caption("Paired against the default Random Forest on the same folds. CatBoost, XGBoost and LightGBM are within one std "
                   "of each other. 'blend_top3' averages the top three and was selected on the same folds, so it is slightly optimistic.")
with tab2:
    p = R / "nested_segments.csv"
    if p.exists():
        s = pd.read_csv(p)
        s = s[s["model"] == meta["model"]]
        for kind, title in [("band", "By price band"), ("make", "By make")]:
            st.subheader(title)
            t = s[s["kind"] == kind][["segment", "n", "MAE", "MedAPE", "MAPE", "Within10"]].round(1)
            st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Expensive cars have larger errors in PKR, but the relative error is similar (median APE). "
                   "Rare makes sit in 'Other'.")
with tab3:
    p = R / "conformal_coverage.csv"
    if p.exists():
        c = pd.read_csv(p)
        c = c[(c["model"] == meta["model"])].copy()
        c["alpha"] = ((1 - c["alpha"]) * 100).round(0).astype(int).astype(str) + "%"
        bands = [x for x in c.columns if x.startswith("cov_")]          # band names differ per dataset
        c = c.rename(columns={"alpha": "Nominal"})[["Nominal", "mode", "coverage", "median_rel_width", *bands]]
        st.dataframe(c.round(3), hide_index=True, width="stretch")
        st.caption("Share of held-out cars whose true price fell inside the range. The app uses 'mondrian'. Cars above PKR 6M are "
                   "under-covered. The old tree-percentile range claimed 80% and covered 72.5%.")
with tab4:
    d = show_csv("Importance on held-out folds", "importance.csv")
    for f, cap in [("p3_shap_global.png", "Average effect of each feature on the price (SHAP)."),
                   ("p3_permutation.png", "Error increase when a column is shuffled, mean and std over folds.")]:
        if (R / "figures" / f).exists():
            st.image(str(R / "figures" / f), caption=cap)

with st.expander("Limits you should know"):
    st.markdown("""
- Data are Sep 2026 asking prices from one day. The model cannot learn price trends and will age again.
- No condition, accident history, colour or assembly (local or imported); the variant text is used as words only.
- Few luxury and rare models: coarse estimates, flagged by a confidence level.
- Prediction intervals assume new cars look like the Sep 2026 cars used for calibration.
- Reported differences between the top three boosting models are not significant.
""")
