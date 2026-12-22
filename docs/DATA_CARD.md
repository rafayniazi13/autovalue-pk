# Data card

Two datasets are used. This card describes the first (May 2022) in detail and the second (Sep 2026, deployed model) in the last section.

## Source
Kaggle, "Dataset of Cars Detail from Pakistan" (author: Qayraise Ali), scraped from PakWheels classified ads.
File: `data/cars_raw.csv`. **Licence: not verified.** Check the terms on the Kaggle dataset page before
redistributing or reusing the data outside this coursework.

## Size and period
- 19,473 rows x 29 columns.
- Ads dated Apr-Jun 2022 (column `Updated on`): 14,949 May 2022 and 416 June 2022 in the cleaned data, 2 April. About 97% is May 2022, so the data has no usable time trend.

## Raw format
Apart from `S.No`, `NAME` and `Price`, every value is a list-string such as `['2018']`; empty values are `[]`.
`Price` is text in lacs or crore (`PKR 27.95 lacs`). The column `Model` actually holds the **year**; make and model are inside `NAME`.

## Cleaning (`carprice/cleaning.py`, thresholds in `config/config.yaml`)

| Step | Rows after |
|---|---|
| Raw | 19,473 |
| Drop 444 scraper-misaligned rows (`local` in the wrong columns) and rows missing price, year, make or model; apply price, year, mileage and engine-size limits | 17,747 |
| Drop exact duplicates | 15,368 |

Row rules: price PKR 100,000 to 37,500,000; year 1970 to 2022; mileage up to 500,000 km; engine size 600 to 7,000 cc (otherwise set to missing).
Missing values are imputed later, inside the modelling pipeline, using training data only.

## Fields used by the model
Make, Car_Model (parsed from `NAME` by rules), Year, Mileage, Engine_Capacity, Transmission, Engine_Type, Registration, Is_Registered, Assembled, Body_Type, Num_Features, and binary flags for the 10 most common equipment items (learned on training rows). `Color` is kept for grouping reposted ads but is not a model input.

## Known issues
- **Duplicates and reposts:** 2,380 exact duplicates removed. Without removal, random-split MAE looked about 10% better than it should (see `reports/dedup_sensitivity.csv`).
- **Parser:** rule-based make/model split. 31 of 51 makes and 245 of 321 models have under 20 rows. Case duplicates (`Ek`/`EK`, `Cj`/`CJ`, `Hs`/`HS`), `Golf` parsed as a make, and `Suzuki Wagon R` parsed as model `Wagon` (consistently). Variants (Vigo vs Revo, VTi vs Oriel) are not separated. See `reports/parse_audit.json`.
- **Imputed values:** 82 rows (0.5%) had a missing engine size or engine type.
- **Registration** mixes cities and provinces (13.8% of rows use a province name) and `Is_Registered` is fully determined by it.
- **Asking prices**, not sale prices; sellers may overprice or underprice.
- **Mileage:** 1,293 listings show 100 km or less (new or unregistered cars).

## Personal data
The columns used contain vehicle attributes and prices only. No names, phone numbers or addresses are in the cleaned data.

## Dataset 2: Pakistan Used Cars Dataset: Prices & Specs 2026 (deployed model)
- **Source:** Kaggle, author Danish Javaid Meo; listings collected from PakWheels on **28 September 2026** (`scraped_at`). 10,589 rows, 60 brands, 193 cities, model years 1961 to 2026.
- **Licence:** "Other": research and educational use only; the original content belongs to PakWheels and its users; no seller names, phone numbers or photos. PakWheels' own terms prohibit scraping, so this project collects nothing from the site, does not store the file in the repository and does not show individual listings.
- **Columns used:** brand, model, variant, year, price_pkr, mileage_km, fuel_type, transmission, engine_cc, city. Not available: assembly (local or imported), body type, equipment list, registration city, colour.
- **Cleaning** (`carprice/ingest2026.py`): price PKR 100,000 to 44,000,000 (the dataset's rounded 99.5th percentile, frozen as a scope constant), model year 1970 to 2026, mileage up to 500,000 km, engine size 600 to 7,000 cc (else missing). 10,589 rows become 10,483. No exact duplicates were found after cleaning.
- **Known issues:** 5% of rows have no variant; 95 rows have mileage removed by the author as implausibly low; 102 rows have no engine size (mostly electric cars); the author flagged 774 prices as statistical outliers (kept unless above the price cap); `city` is the city of the ad, not the registration city.
- **Single snapshot:** all rows share one date, so the data carries no trend information.
