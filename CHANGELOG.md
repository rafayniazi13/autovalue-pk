# Changelog

## 2.0.0 (December 2026)
- Import Cost follows the 2026 rules: fixed US$ amounts only up to 1,300 cc (S.R.O. 771(I)/2023 deleted the rest in 2023), vehicle levy added, age counted from 1 January after manufacture, a commercial-import route with no age limit and the extra 30% regulatory duty (S.R.O. 1065(I)/2026), and a new-car route.
- Deployed 2026 model is now XGBoost with a monotonic constraint on mileage (price can never rise with kilometres); behaviour checks saved in `reports/sep2026/sanity_checks.json`, unconstrained results in `reports/sep2026/unconstrained/`. CatBoost lost most of its accuracy under the same constraint.
- Rebuilt as the `carprice` package with configuration files, a one-command runner (`run.ps1`) and pinned dependencies.
- Leakage-safe pipeline: every fitted step lives inside one sklearn pipeline; tests prove nothing sees held-out data.
- Honest evaluation: random and grouped splits, repeated and nested cross-validation, error metrics beyond RMSE, per-segment errors.
- Gradient boosting (XGBoost, LightGBM, CatBoost) tuned with Optuna against the required Linear Regression, Decision Tree and Random Forest baselines.
- Conformal prediction intervals with measured coverage; SHAP and permutation explanations.
- Second dataset profile (PakWheels ads collected 28 Sep 2026); market-shift analysis between 2022 and 2026; model retrained on the 2026 data.
- Streamlit app v2 with ten pages, input validation, batch mode and an import calculator (13 currencies at State Bank rates, three import routes under the 2026 rules with sources and dates, break-even price abroad and landed cost) compared against the model's local price.
- Model card, data card and a CI workflow (lint and tests).
- Removed the original app and scripts (still available at the git tag `baseline-v1`).

## 1.0.0 (baseline-v1)
- Semester prototype: Linear Regression, Decision Tree and Random Forest on May 2022 listings, single Streamlit page.
