"""Behavioural sanity checks of the deployed model, saved to reports/<profile>/sanity_checks.json.

1. Mileage: for each common model, the same car at 150,000 km must not be priced above the same car at 15,000 km.
2. Year: a model year one newer than the previous (same mileage) must not be priced more than 5% lower.
These are properties a buyer expects; the mileage one is enforced by a monotonic constraint, the year one is only checked."""
import json

from carprice.appcore import default_inputs, estimate, load_assets
from carprice.config import resolve
from carprice.guards import validate_inputs


def run_sanity(min_listings=60, tolerance=0.02, year_drop=0.05):
    a = load_assets()
    R = a.rules
    models = sorted(((v["n"], k) for k, v in R["models"].items() if v["n"] >= min_listings), reverse=True)
    mil_n = mil_bad = yr_n = yr_bad = 0
    worst = []
    for _, key in models:
        make, model = key.split("|")
        spec, base = R["models"][key], default_inputs(R, make, model)
        lo, hi = {**base, "mileage": 15000}, {**base, "mileage": 150000}
        if not validate_inputs(lo, R)[0] and not validate_inputs(hi, R)[0]:
            p_lo, p_hi = estimate(lo, a)["price"], estimate(hi, a)["price"]
            mil_n += 1
            if p_hi > p_lo * (1 + tolerance):
                mil_bad += 1
                worst.append({"check": "mileage", "model": key, "price_15k": round(p_lo), "price_150k": round(p_hi)})
        years = [y for y in range(spec["year_range"][0], spec["year_range"][1] + 1) if spec["year_counts"].get(str(y), 0) >= 8]
        prev = None
        for y in years:
            v = {**base, "year": y, "mileage": 60000}
            if validate_inputs(v, R)[0]:
                prev = None
                continue
            p = estimate(v, a)["price"]
            if prev is not None and y - prev[0] == 1:
                yr_n += 1
                if p < prev[1] * (1 - year_drop):
                    yr_bad += 1
                    worst.append({"check": "year", "model": key, "year": [prev[0], y], "price": [round(prev[1]), round(p)]})
            prev = (y, p)
    res = {"models_checked": len(models), "min_listings": min_listings,
           "mileage": {"models_tested": mil_n, "violations": mil_bad, "tolerance_pct": tolerance * 100},
           "year": {"year_pairs_tested": yr_n, "violations": yr_bad, "drop_threshold_pct": year_drop * 100},
           "violations": worst[:20]}
    out = resolve(a.cfg, "reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sanity_checks.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
