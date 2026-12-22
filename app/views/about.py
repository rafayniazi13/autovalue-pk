import streamlit as st
import ui

ui.page_header("About, Method and Limits")
st.markdown("""
**Project:** Predicting used car prices in Pakistan from PakWheels listings.
**Course:** AIC354 Machine Learning Fundamentals, COMSATS University Islamabad, Wah Campus.
**Team:** 3 members.
""")
meta = ui.assets().meta
st.subheader("Method")
st.markdown(f"""
- **Data:** Kaggle "Pakistan Used Cars Dataset: Prices & Specs 2026" (PakWheels ads collected 28 Sep 2026, 10,589 raw rows, {meta['trained_on_rows']:,} after cleaning; research and educational use). The earlier May 2022 dataset (19,473 ads) is used to measure how the market changed.
- **Model:** {meta['label']} on ln(1 + price), chosen by nested grouped cross-validation among Linear Regression, Decision Tree,
  Random Forest, HistGradientBoosting, XGBoost, LightGBM and CatBoost.
- **Uncertainty:** conformal prediction intervals calibrated on out-of-fold errors, with measured coverage.
- **Explanations:** SHAP values for each estimate.
- **Evaluation:** leakage-safe pipeline, reposted ads kept on one side of every split, tuning inside training folds.
""")
st.subheader("Checks on your inputs")
st.markdown("""
- Engine size, transmission, fuel and variant can only be chosen from values seen for that model.
- Model year must lie within the years the model appears in the data (up to 2026).
- Mileage must be plausible for the age of the car.
- Models with fewer than 3 training listings are not offered. Every estimate shows a confidence level.
- Impossible inputs are rejected with a reason instead of producing a number.
""")
st.subheader("Limitations")
st.markdown("""
- **One-day snapshot:** all ads were collected on 28 September 2026, so the model has no price trend and will go stale. The market-adjustment factor is your own what-if, not a learned value.
- **Not modelled:** condition, accident history, colour, assembly (local or imported), body type, equipment, seller type, negotiation. Variant text is used as words only.
- **Asking prices**, not sale prices.
- **Rare and luxury models** get coarse estimates. Cars above PKR 6M have the weakest interval coverage.
- **Import cost** works out what you can pay abroad and still break even, and the landed cost of a quote, in any of 13 currencies at the State Bank's published rates. It follows the 2026 rules for three routes (overseas Pakistanis, commercial importers of used cars of any age, new cars), with sources and dates on the page; customs duty and import income tax depend on the car and the importer, so you enter them. **You type the price abroad:** there is no free source of foreign used-car prices, and foreign sites forbid collection. Rules change, so confirm before acting.
- An estimate is information, not a valuation or financial advice.
""")
st.caption("Source code and reports: see the repository README and the `docs/` folder.")
