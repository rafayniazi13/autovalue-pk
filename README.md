# AutoValue PK: Used Car Price Prediction (Pakistan)

Predicts the asking price (PKR) of a used car from its PakWheels listing details, with a calibrated range and an explanation.
Course project for **AIC354 Machine Learning Fundamentals**, COMSATS University Islamabad, Wah Campus.

Team: 3 members.

## What this project does

- Cleans two PakWheels datasets from Kaggle: 19,473 ads from May 2022 (15,368 usable rows) and 10,589 ads collected on
  28 September 2026 (10,483 usable rows).
- Measures how much the market moved between the two snapshots, and how wrong a 2022 model is on 2026 listings.
- Trains Linear Regression, Decision Tree, Random Forest and gradient-boosting models (XGBoost, LightGBM, CatBoost) on the log of the
  price. The app serves the September 2026 model (XGBoost with a monotonic constraint on mileage).
- Evaluates honestly: leakage-safe pipeline, random and grouped splits (reposted ads stay on one side), repeated and nested
  cross-validation, per-price-band and per-make errors.
- Produces prediction intervals with measured coverage (conformal prediction) and SHAP explanations.
- Streamlit app with ten pages: price estimator, deal analyzer, market explorer, depreciation curves, car comparison, import
  landed cost, batch CSV, model performance, market change and about.

All reported numbers are produced by code in this repository and saved under `reports/`.

## Quick start (Windows PowerShell, Python 3.12)

The raw listing data is third-party content and is not in the repository. Download it first (see `data/README.md`):
`data/cars_raw.csv` (May 2022) and `data/external/pakwheels_used_cars_2026_clean.csv` (Sep 2026).

```powershell
git clone https://github.com/rafayniazi13/autovalue-pk
cd autovalue-pk
.\run.ps1 setup        # creates .venv and installs requirements.txt
.\run.ps1 quick26      # clean and evaluate the 2026 data (about 2 minutes)
.\run.ps1 test         # tests, including the no-leakage tests and a render test of every page
.\run.ps1 app          # start the app (the trained 2026 model is in the repository)
```

`.\run.ps1 full` reproduces everything for both datasets (tuning, final models, explanations, market-shift analysis; about
90 minutes). All tasks are listed at the top of `run.ps1`.

## How it works

```mermaid
flowchart LR
    A[Raw listings CSV] --> B[Row-level cleaning<br/>fixed rules only]
    B --> C[Pipeline: imputers, one-hot,<br/>scaler, variant words, log target, model]
    C --> D[Random + grouped CV<br/>nested Optuna tuning]
    D --> E[reports/]
    C --> F[Conformal intervals + SHAP]
    C --> G[models/sep2026/final_model.pkl]
    G --> H[Streamlit app]
```

The key design rule: anything that **learns** from data (medians, category lists, the variant word list, scalers, the model) lives
inside the scikit-learn `Pipeline`, so cross-validation refits it on the training fold only. `tests/test_leakage.py` checks this.

## Repository layout

| Path | Purpose |
|---|---|
| `carprice/` | Package: parsing, cleaning, features, pipeline, evaluation, tuning, conformal intervals, explanations, drift, app core |
| `config/` | `config.yaml` (2022), `config_2026.yaml` (2026), `import_duties.yaml` (import rules with sources and dates) |
| `app/` | Streamlit app (`main.py`, `ui.py`, `views/`) |
| `models/` | `may2022/` and `sep2026/`: final model and its settings |
| `reports/` | `may2022/` and `sep2026/`: saved metrics, CV results, segment errors, coverage, importance, drift, figures |
| `tests/` | pytest suite |
| `docs/` | `MODEL_CARD.md`, `DATA_CARD.md` |
| `data/` | Download instructions only (see `data/README.md`) |

The original prototype is the git tag `baseline-v1`. Changes are listed in `CHANGELOG.md`.

## Limitations (read before using the numbers)

- The 2026 data is a **single-day snapshot** (28 September 2026): the model has no price trend and will age. A 2022 model is about
  four years stale; the measured gap is in `reports/sep2026/drift.json`.
- Condition, accident history, colour, assembly (local or imported), body type and equipment are not modelled.
- Few luxury and rare models, so estimates for them are coarse.
- Asking prices, not final sale prices.
- Import cost: you type the price abroad (there is no free source of foreign used-car prices); the app converts it at State Bank rates, adds duty and works out the break-even price. Three routes follow the 2026 rules: overseas Pakistanis (gift or transfer of residence: fixed US$ amounts up to 1,300 cc, cars up to three years old, plus the vehicle levy), commercial importers (used cars of any age since 1 July 2026, percentage duties with an extra 30% regulatory duty) and new cars. Rates, sources and dates are in `config/import_duties.yaml`; customs duty and import income tax depend on the car and the importer and are entered by the user. Rules change, so confirm before acting.

See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md` for details. The listing data belongs to PakWheels and its users and is used under
the Kaggle authors' research and educational licences.

## Data and model use

For research and educational use only. The models and reports are derived from third-party PakWheels listings; see [data/README.md](data/README.md) for sources.
