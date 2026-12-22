# Data (not stored in this repository)

The listing data is third-party content and is **not** committed. Download it yourself and place the files exactly as below.
Both datasets are listings collected from PakWheels by Kaggle users; check each Kaggle page for its current terms.
PakWheels' own terms prohibit automated scraping, so this project does not collect data from the site.

| File to create | Source | Used for |
|---|---|---|
| `data/cars_raw.csv` | Kaggle, "Dataset of Cars Detail from Pakistan" (Qayraise Ali), ads from Apr-Jun 2022, 19,473 rows | May 2022 baseline and drift analysis |
| `data/external/pakwheels_used_cars_2026_clean.csv` | Kaggle, "Pakistan Used Cars Dataset: Prices & Specs 2026" (Danish Javaid Meo), collected 28 Sep 2026, 10,589 rows. Licence: research and educational use only; content belongs to PakWheels and its users | Current-market model (default in the app) |

Then run `.\run.ps1 all`. Derived files (`data/processed/`) are created locally and are also git-ignored.

## Optional: your own check set
Copy 30 to 50 current listings by hand (normal browsing, no scraping) into `data/manual_check.csv` using the columns of
`docs/manual_check_template.csv`, then run `python -m carprice check --config config/config_2026.yaml`.
These rows are never used for training, so the result is an independent test of how current the model is.
