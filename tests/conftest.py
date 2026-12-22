from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carprice.config import load_config


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["models"]["random_forest"]["n_estimators"] = 20   # keep tests fast
    return c


@pytest.fixture()
def toy(cfg):
    """A small synthetic cleaned frame with missing values and a rare equipment item."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "Make": rng.choice(["Toyota", "Honda", "Suzuki"], n),
        "Car_Model": rng.choice(["Corolla", "City", "Alto"], n),
        "Year": rng.integers(2005, 2022, n),
        "Mileage": rng.integers(1000, 200000, n).astype(float),
        "Engine_Capacity": rng.choice([660.0, 1000.0, 1300.0, 1800.0], n),
        "Transmission": rng.choice(["Manual", "Automatic"], n),
        "Engine_Type": rng.choice(["Petrol", "Diesel"], n),
        "Registration": rng.choice(["Lahore", "Karachi", "Un-Registered"], n),
        "Is_Registered": 1,
        "Assembled": "Local",
        "Color": rng.choice(["White", "Black", "Silver"], n),
        "Body_Type": rng.choice(["Sedan", "Hatchback"], n),
        "Num_Features": rng.integers(0, 12, n),
        "Features": ["ABS|Air Bags" if i % 2 else "Air Conditioning" for i in range(n)],
    })
    df["Price"] = 5e5 + (df["Year"] - 2000) * 1e5 + df["Engine_Capacity"] * 800 + rng.normal(0, 5e4, n)
    df.loc[::17, "Mileage"] = np.nan
    return df


ROOT = Path(__file__).resolve().parent.parent
HAS_2022 = (ROOT / "data" / "cars_raw.csv").exists()
HAS_2026_APP = all((ROOT / f).exists() for f in ["data/processed/cars_2026_clean.csv", "models/sep2026/final_meta.json",
                                                  "models/sep2026/final_model.pkl"])
needs_2022 = pytest.mark.skipif(not HAS_2022, reason="data/cars_raw.csv not downloaded (see data/README.md)")
needs_app = pytest.mark.skipif(not HAS_2026_APP, reason="2026 data or model missing (see data/README.md, run .\\run.ps1 full)")
