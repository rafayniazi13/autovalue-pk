"""Input guardrails for the app and batch mode. Rules are learned from the cleaned training data,
so the app only accepts inputs the model has evidence for. Nothing here depends on Streamlit."""
import math
from datetime import date

import pandas as pd

MIN_LISTINGS = 3        # make/models with fewer training rows are not offered
SMALL_MODEL = 10        # below this, year ranges are widened and spec values are not filtered
MIN_COUNT, MIN_SHARE = 2, 0.01
YEAR_MARGIN_SMALL = 2
MILEAGE = {"max_km": 500000, "base_km": 20000, "per_year_km": 40000,
           "warn_base_km": 10000, "warn_per_year_km": 25000, "low_km": 2000, "low_km_min_age": 3}


class InputValidationError(ValueError):
    def __init__(self, errors, warnings=None):
        self.errors, self.warnings = list(errors), list(warnings or [])
        super().__init__("; ".join(self.errors))


def _robust_year_range(years):
    """Observed min/max year, ignoring isolated outliers (a year with <=2 listings far from the next one)."""
    counts = pd.Series(list(years)).value_counts().sort_index()
    ys = [int(y) for y in counts.index]
    lo, hi = 0, len(ys) - 1
    while lo < hi and counts[ys[lo]] <= 2 and ys[lo + 1] - ys[lo] > 8:
        lo += 1
    while hi > lo and counts[ys[hi]] <= 2 and ys[hi] - ys[hi - 1] > 8:
        hi -= 1
    return ys[lo], ys[hi]


def _allowed(series, *fallbacks, avoid=("Unknown",)):
    """Allowed values and default. If a model has no values at all (all missing), fall back to the
    make level and then to the whole dataset."""
    for cand in (series, *fallbacks):
        if len(cand.dropna()):
            series = cand.dropna()
            break
    vc, n = series.value_counts(), len(series)
    keep = [v for v, c in vc.items() if c >= MIN_COUNT and c / n >= MIN_SHARE] if n >= SMALL_MODEL else list(vc.index)
    keep = [v for v in keep if v not in avoid] or keep or [vc.index[0]]
    return keep, next(v for v in vc.index if v in keep)


def _pick(model_rows, make_rows, all_rows, col, cast=None):
    """Allowed values and default for one column, falling back to make level, then all data."""
    vals, dflt = _allowed(model_rows[col], make_rows[col], all_rows[col])
    return ([int(v) for v in vals], int(dflt)) if cast else (vals, dflt)


def build_rules(df, cfg):
    """Per make and model: what the data supports (years, engine sizes, transmission, fuel, variants)."""
    ref = int(cfg["cleaning"]["year_max"])
    city_counts = df["City"].value_counts()
    rules = {"reference_year": ref, "cc": {"min": cfg["cleaning"]["cc_min"], "max": cfg["cleaning"]["cc_max"]},
             "cities": [c for c in city_counts.index if city_counts[c] >= 5],
             "price_range": [float(df["Price"].min()), float(df["Price"].max())], "models": {}}
    mk_range = {m: _robust_year_range(g["Year"]) for m, g in df.groupby("Make")}
    for (make, model), g in df.groupby(["Make", "Car_Model"]):
        n = len(g)
        m_lo, m_hi = mk_range[make]
        lo, hi = _robust_year_range(g["Year"]) if n >= SMALL_MODEL else (
            int(g["Year"].min()) - YEAR_MARGIN_SMALL, int(g["Year"].max()) + YEAR_MARGIN_SMALL)
        lo, hi = max(lo, m_lo), min(hi, m_hi, ref)
        gm = df[df["Make"] == make]
        has_cc = g["Engine_Capacity"].notna().sum() >= max(1, n // 2)
        cc, cc_d = _pick(g, gm, df, "Engine_Capacity", cast=int) if has_cc else ([], 0)
        tr, tr_d = _pick(g, gm, df, "Transmission")
        et, et_d = _pick(g, gm, df, "Engine_Type")
        vc = g["Variant"][g["Variant"] != ""].value_counts()
        rules["models"][f"{make}|{model}"] = {
            "make": make, "model": model, "n": int(n), "year_range": [int(lo), int(hi)],
            "year_counts": {str(int(y)): int(c) for y, c in g["Year"].value_counts().items()},
            "cc_allowed": sorted(cc), "cc_default": int(cc_d), "cc_optional": True,
            "transmissions": sorted(tr), "transmission_default": tr_d,
            "engine_types": sorted(et), "engine_type_default": et_d,
            "variants": [v for v, c in vc.items() if c >= 2][:60], "variant_default": vc.index[0] if len(vc) else "",
            "mileage_median": int(round(g["Mileage"].median(), -3)) if g["Mileage"].notna().any() else 50000}
    return rules


def eligible_makes(rules):
    return sorted({m["make"] for m in rules["models"].values() if m["n"] >= MIN_LISTINGS})


def eligible_models(rules, make):
    return sorted(m["model"] for m in rules["models"].values() if m["make"] == make and m["n"] >= MIN_LISTINGS)


def comparable_count(rules, make, model, year, window=3):
    spec = rules["models"].get(f"{make}|{model}")
    return 0 if not spec else sum(c for y, c in spec["year_counts"].items() if abs(int(y) - int(year)) <= window)


def confidence_level(count):
    return "High" if count >= 30 else "Medium" if count >= 10 else "Low"


def mileage_limits(year, today_year):
    age = max(0, today_year - int(year))
    r = MILEAGE
    return (min(r["max_km"], r["base_km"] + r["per_year_km"] * age),
            min(r["max_km"], r["warn_base_km"] + r["warn_per_year_km"] * age), age)


def _num(inp, key, label, errors):
    v = inp.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        errors.append(f"{label} must be a number.")
        return None
    return v


def validate_inputs(inp, rules, today_year=None):
    """Returns (errors, warnings); never raises. Mileage plausibility uses the car's real age today."""
    today_year = today_year or date.today().year
    errors, warnings = [], []
    make, model = inp.get("make"), inp.get("car_model")
    spec = rules["models"].get(f"{make}|{model}")
    if spec is None:
        return [f"'{make} {model}' is not a known make and model combination."], warnings
    if spec["n"] < MIN_LISTINGS:
        return [f"Only {spec['n']} training listing(s) exist for {make} {model}; at least {MIN_LISTINGS} are needed."], warnings

    year, year_ok = _num(inp, "year", "Year", errors), False
    if year is not None:
        if int(year) != year:
            errors.append("Year must be a whole number.")
        else:
            year, (lo, hi) = int(year), spec["year_range"]
            if year > rules["reference_year"]:
                errors.append(f"The model was trained on listings up to model year {rules['reference_year']}; "
                              f"newer model years cannot be estimated.")
            elif year < lo or year > hi:
                errors.append(f"{make} {model} appears in the training data only for model years {lo} to {hi}.")
            else:
                year_ok = True

    mileage = _num(inp, "mileage", "Mileage", errors)
    if mileage is not None:
        if mileage < 0:
            errors.append("Mileage cannot be negative.")
        elif mileage > MILEAGE["max_km"]:
            errors.append(f"Mileage of {mileage:,.0f} km is outside the supported range (0 to {MILEAGE['max_km']:,} km).")
        elif year_ok:
            hard, warn, age = mileage_limits(year, today_year)
            if mileage > hard:
                errors.append(f"A {year} car ({age} years old) cannot realistically have {mileage:,.0f} km "
                              f"(maximum accepted: {hard:,.0f} km).")
            elif mileage > warn:
                warnings.append(f"{mileage:,.0f} km is very high for a {year} car; the estimate may be less reliable.")
            elif age >= MILEAGE["low_km_min_age"] and mileage < MILEAGE["low_km"]:
                warnings.append(f"{mileage:,.0f} km is unusually low for a {year} car; please check the value.")

    cc_raw = inp.get("engine_capacity")
    cc = None if cc_raw is None or (isinstance(cc_raw, float) and math.isnan(cc_raw)) else _num(inp, "engine_capacity", "Engine capacity", errors)
    if cc is not None:
        if cc < rules["cc"]["min"] or cc > rules["cc"]["max"]:
            errors.append(f"Engine capacity of {cc:,.0f} cc is outside the supported range "
                          f"({rules['cc']['min']} to {rules['cc']['max']} cc).")
        elif int(cc) not in spec["cc_allowed"]:
            errors.append(f"{cc:,.0f} cc is not an engine size found for {make} {model} "
                          f"(found: {', '.join(map(str, spec['cc_allowed']))} cc).")

    for key, label, allowed in [("transmission", "Transmission", spec["transmissions"]),
                                ("engine_type", "Fuel type", spec["engine_types"])]:
        if inp.get(key) not in allowed:
            errors.append(f"{label} '{inp.get(key)}' is not valid for {make} {model} (valid: {', '.join(allowed)}).")
    if inp.get("city") not in rules["cities"]:
        errors.append(f"City '{inp.get('city')}' is not a known value.")
    variant = inp.get("variant") or ""
    if not isinstance(variant, str) or len(variant) > 120:
        errors.append("Variant must be text of at most 120 characters.")
    elif variant and variant not in spec["variants"]:
        warnings.append(f"Variant '{variant}' was not seen for {make} {model}; only words the model knows will count.")

    if year_ok:
        comp = comparable_count(rules, make, model, year)
        if comp < 10:
            warnings.append(f"Low confidence: only {comp} training listing(s) of {make} {model} are within 3 model years of {year}.")
    return errors, warnings


def check_inputs(inp, rules, today_year=None):
    errors, warnings = validate_inputs(inp, rules, today_year)
    if errors:
        raise InputValidationError(errors, warnings)
    return warnings
