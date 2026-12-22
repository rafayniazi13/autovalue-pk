# Model card

## Intended use
Estimate a reference asking price (PKR) for a used car listed on PakWheels, with a range and an explanation, for a university
demonstration. **Not** for financial, insurance or legal decisions, and not a replacement for an inspection or a dealer valuation.

## Model
Regression on `ln(1 + price)`, converted back to PKR. Preprocessing and model sit in one scikit-learn `Pipeline`: median and
most-frequent imputation, one-hot encoding (categories under 20 training rows pooled), scaling, the 60 most common variant
words (learned on the training fold only) and the model.

**Deployed:** XGBoost (583 trees, learning rate 0.039, depth 8) with a
**monotonic constraint on mileage** (more kilometres can lower or keep the price but never raise it), trained on 10,483
listings collected on 28 September 2026. Settings, training date and library versions are in `models/sep2026/final_meta.json`.
The deployed model is a configured choice (`deploy_model` in `config/config_2026.yaml`), not the lowest mean error: CatBoost is
435,745 but cannot take the mileage constraint without losing most of its accuracy.

Models compared: Linear Regression, Decision Tree, Random Forest (the three required by the proposal), XGBoost, LightGBM and
CatBoost. The boosters and a second Random Forest are tuned with Optuna inside each training fold.

## Data
See `DATA_CARD.md`. Training data: Pakistan Used Cars Dataset: Prices & Specs 2026 (Kaggle, research and educational use).
The May 2022 dataset is used for the baseline audit and the market-shift analysis.

## Evaluation protocol
- Random and grouped splits (reposted ads stay together), 5-fold CV repeated 3 times, mean and standard deviation.
- Nested cross-validation: hyperparameters are tuned on training rows only.
- Metrics: MAE, MSE, RMSE, R2, MAPE, median APE, share within +/-10% and +/-20%, RMSLE; per price band and per make.

## Results (September 2026 data, nested grouped 5-fold CV)

| Model | MAE (PKR) | R2 | Median APE | Within +/-10% |
|---|---|---|---|---|
| CatBoost | 435,745 +/- 20,335 | 0.937 | 6.2% | 68% |
| Random Forest (tuned) | 441,979 +/- 26,354 | 0.929 | 6.2% | 68% |
| LightGBM | 450,495 +/- 16,966 | 0.935 | 6.4% | 67% |
| **XGBoost (deployed, mileage constraint)** | 452,949 +/- 26,793 | 0.931 | 6.3% | 67% |
| Random Forest (default) | 460,829 +/- 16,364 | 0.926 | 6.4% | 67% |
| Decision Tree | 592,267 +/- 11,684 | 0.893 | 8.0% | 58% |
| Linear Regression | 604,121 +/- 24,628 | 0.876 | 8.2% | 58% |

Folds in which each model beats the default Random Forest: CatBoost 5 of 5 (gain 25,083), Random Forest (tuned) 5 of 5 (gain 18,850), LightGBM 5 of 5 (gain 10,333), XGBoost 2 of 5 (gain 7,880).
The deployed XGBoost, which carries the mileage constraint, is inside the fold noise of the default forest. By price band (median APE): 2.5-4.5M 5.5%, 4.5-8M 4.6%, <2.5M 9.6%, >8M 6.4%.

**Effect of the mileage constraint** (same five folds, XGBoost): MAE rises from 435,968 to 452,949, a change of +16,981 PKR per
fold (spread 22,660, better in 1 of 5 folds), inside the fold-to-fold noise. CatBoost with the same constraint scored an MAE of
747,729 (R2 0.873, median APE 12.4%), so it is kept unconstrained in the comparison. Unconstrained results are kept in `reports/sep2026/unconstrained/`.

**Prediction intervals** (conformal, per-price-bin, measured on held-out folds): the 80% interval covers 81.8% of cars overall
(80% <2.5M, 84% 2.5-4.5M, 87% 4.5-8M, 74% >8M); the 90% interval covers 91.4%
(90% <2.5M, 93% 2.5-4.5M, 93% 4.5-8M, 85% >8M).

**Market shift.** The 2022 model (CatBoost, May 2022 data) applied to 8,672 listings from 2026 (model years up to 2022) has a
median error of 28% against 5.7% on its own data, under-predicts 96% of them,
and only 8% are within +/-10%. For the same make, model and model year, asking prices are about
1.31 times the 2022 level, unevenly (about 1.05 for KIA and Hyundai, 1.3 to 1.4 for
Toyota, Suzuki and Honda). Details: `reports/sep2026/drift.json`.

## Explainability
SHAP (exact TreeSHAP from XGBoost), permutation importance on held-out folds and a per-car explanation (`carprice/explain.py`). The largest
permutation importances are Engine size (1.53M PKR), Year (1.40M PKR), Transmission (0.49M PKR). SHAP describes the model, not causes.

## Application safeguards
Inputs are validated against what the training data contains (allowed years up to 2026, engine sizes, categories, plausible
mileage); impossible or unsupported inputs are refused with a reason. Estimates show a confidence level and a calibrated range. A
user-controlled market adjustment factor (default 1.00) is the only way prices are scaled and is always labelled.

## Limitations
- **One-day snapshot:** all training ads were collected on 28 September 2026. The model has no price trend and will age; retrain on a newer file.
- **Not modelled:** condition, accident history, colour, assembly (local or imported), body type, equipment, seller type.
- **Coverage gaps:** rare makes and models get coarse estimates; only 178 make and model combinations have enough listings, and a car that is not sold in Pakistan cannot be priced.
- **Error in PKR is larger for expensive cars**, although the relative error is similar.
- **Asking prices:** the target is what sellers asked, not what buyers paid.
- **Prediction intervals** are calibrated on 2026 data; the top price band is under-covered and, if the market shifts, real coverage will drop.
- **Differences among the top three boosting models** are within the fold-to-fold noise.
- **Sanity checks** (`reports/sep2026/sanity_checks.json`): across the 33 most common models 1 of 234 consecutive model-year pairs are priced more than 5% lower for the newer year (Honda Civic 2001 to 2002), and, with the mileage constraint, 0 of 33 models are priced higher at 150,000 km than at 15,000 km. Before the constraint, 3 models broke the mileage rule by 3% to 9%. Year and other features, such as engine size, have no constraint.
- **Foreign prices** are not looked up by the import page: the user types the quote abroad.

## Ethics and misuse
A wrong estimate can mislead a buyer or seller. The app shows an interval, a confidence level and the data date. Do not present
the number as a guaranteed price. The training data is third-party content used under its research and educational licence and
is not redistributed.

## Reproduce
`.\run.ps1 full` regenerates every number referenced here (after downloading the data; see `data/README.md`).
