"""Application logic with no Streamlit dependency: estimate, explain, compare, deal check,
depreciation curves, batch prediction and import landed cost. The pages only draw this."""
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from carprice.cleaning import load_clean
from carprice.config import load_config, resolve
from carprice.conformal import ConformalIntervals
from carprice.explain import explain_prediction
from carprice.guards import (  # noqa: F401  (eligible_* are re-exported for the pages)
    InputValidationError,
    build_rules,
    check_inputs,
    comparable_count,
    confidence_level,
    eligible_makes,
    eligible_models,
    validate_inputs,
)
from carprice.pipeline import feature_columns

MAX_BATCH_ROWS = 2000
INTERVAL_KEYS = {80: "mondrian_20", 90: "mondrian_10"}


@dataclass
class Assets:
    cfg: dict
    df: pd.DataFrame
    rules: dict
    model: object
    meta: dict
    intervals: dict


APP_CONFIG = "config/config_2026.yaml"     # the app serves the current-market (Sep 2026) model


@lru_cache(maxsize=2)
def load_assets(config=APP_CONFIG):
    cfg = load_config(config)
    df = load_clean(cfg)
    with open(resolve(cfg, "models") / "final_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    model = joblib.load(resolve(cfg, "models") / "final_model.pkl")
    ivs = {lvl: ConformalIntervals.from_dict(meta["conformal"][key]) for lvl, key in INTERVAL_KEYS.items()}
    return Assets(cfg, df, build_rules(df, cfg), model, meta, ivs)


def default_inputs(rules, make, model):
    s = rules["models"][f"{make}|{model}"]
    return {"make": make, "car_model": model, "variant": s["variant_default"],
            "year": min(max(2020, s["year_range"][0]), s["year_range"][1]),
            "mileage": s["mileage_median"], "engine_capacity": s["cc_default"] if s["cc_allowed"] else None,
            "transmission": s["transmission_default"], "engine_type": s["engine_type_default"],
            "city": "Lahore" if "Lahore" in rules["cities"] else rules["cities"][0]}


def car_frame(inp, assets):
    cc = inp.get("engine_capacity")
    row = {"Make": inp["make"], "Car_Model": inp["car_model"], "Variant": inp.get("variant") or "",
           "Transmission": inp["transmission"], "Engine_Type": inp["engine_type"], "City": inp["city"],
           "Year": int(inp["year"]), "Mileage": float(inp["mileage"]),
           "Engine_Capacity": float("nan") if cc is None or pd.isna(cc) else float(cc)}
    return pd.DataFrame([row])[feature_columns(assets.cfg)]


def estimate(inp, assets, adjustment=1.0, level=80):
    """Validate, predict, add the conformal interval. `adjustment` is a user what-if multiplier (default 1.0)."""
    warnings = check_inputs(inp, assets.rules)
    if not (0.2 <= adjustment <= 5):
        raise InputValidationError(["Market adjustment factor must be between 0.2 and 5."])
    X = car_frame(inp, assets)
    base = float(assets.model.predict(X)[0])
    lo, hi = assets.intervals[level].predict_interval(np.array([base]))
    comp = comparable_count(assets.rules, inp["make"], inp["car_model"], inp["year"])
    return {"price": base * adjustment, "low": float(lo[0]) * adjustment, "high": float(hi[0]) * adjustment,
            "price_2022": base, "level": level, "adjustment": adjustment, "comparable": comp,
            "confidence": confidence_level(comp), "warnings": warnings}


def explain(inp, assets, adjustment=1.0, top=8):
    ex = explain_prediction(assets.model, car_frame(inp, assets), assets.cfg, top=top)
    ex["base_price"] *= adjustment
    ex["prediction"] *= adjustment
    for s in ex["steps"]:
        s["effect_pkr"] *= adjustment
    return ex


def comparable_summary(inp, assets, year_window=1):
    """Summary of similar listings in the data (same make and model, model year within the window).
    Summaries only: individual third-party listings are never shown."""
    d = assets.df
    d = d[(d["Make"] == inp["make"]) & (d["Car_Model"] == inp["car_model"]) & ((d["Year"] - inp["year"]).abs() <= year_window)]
    if d.empty:
        return {"n": 0}
    q = d["Price"].quantile([0.25, 0.5, 0.75])
    return {"n": len(d), "median": float(q[0.5]), "p25": float(q[0.25]), "p75": float(q[0.75]),
            "min": float(d["Price"].min()), "max": float(d["Price"].max()),
            "median_mileage": float(d["Mileage"].median()) if d["Mileage"].notna().any() else None}


def classify_deal(asking, est):
    """Compare an asking price with the estimate and its interval (all on the same, adjusted scale)."""
    diff = asking / est["price"] - 1
    if asking < est["low"]:
        label, kind = "Underpriced", "good"
    elif asking > est["high"]:
        label, kind = "Overpriced", "bad"
    elif abs(diff) <= 0.05:
        label, kind = "Fair", "neutral"
    else:
        label, kind = ("Fair, low side", "neutral") if diff < 0 else ("Fair, high side", "neutral")
    return {"label": label, "kind": kind, "diff_pct": diff * 100, "gap_pkr": asking - est["price"]}


def depreciation_curve(inp, assets, adjustment=1.0):
    """Model prediction by model year at the typical mileage for that year, plus observed median asking prices."""
    d = assets.df[(assets.df["Make"] == inp["make"]) & (assets.df["Car_Model"] == inp["car_model"])]
    lo, hi = assets.rules["models"][f"{inp['make']}|{inp['car_model']}"]["year_range"]
    years = list(range(lo, hi + 1))
    med = d.groupby("Year")["Mileage"].median()
    known = med.index.values
    typical = np.interp(years, known, med.values) if len(known) else np.full(len(years), inp["mileage"])
    rows = []
    for y, km in zip(years, typical):
        probe = {**inp, "year": y, "mileage": float(km)}
        rows.append(car_frame(probe, assets))
    pred = assets.model.predict(pd.concat(rows, ignore_index=True))
    obs = d.groupby("Year")["Price"].agg(["median", "count"])
    out = pd.DataFrame({"Year": years, "Typical mileage": typical.round(-3), "Model price": pred * adjustment})
    out["Observed median"] = out["Year"].map(obs["median"]) * adjustment
    out["Listings"] = out["Year"].map(obs["count"]).fillna(0).astype(int)
    out.loc[out["Listings"] < 3, "Observed median"] = np.nan
    newest = out["Model price"].iloc[-1]
    out["Price vs newest year (%)"] = out["Model price"] / newest * 100
    return out


# ------------------------------------------------------------------ batch
BATCH_COLUMNS = ["make", "model", "variant", "year", "mileage", "engine_capacity", "transmission", "engine_type", "city"]
REQUIRED = ["make", "model", "year", "mileage"]


def sanitize_cell(v):
    """Neutralise spreadsheet formula injection in text echoed back into a downloadable CSV."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def batch_template(assets):
    inp = default_inputs(assets.rules, "Toyota", "Corolla")
    row = {"make": inp["make"], "model": inp["car_model"], "variant": inp["variant"], "year": inp["year"],
           "mileage": inp["mileage"], "engine_capacity": inp["engine_capacity"], "transmission": inp["transmission"],
           "engine_type": inp["engine_type"], "city": inp["city"]}
    return pd.DataFrame([row], columns=BATCH_COLUMNS)


def batch_predict(raw, assets, adjustment=1.0, level=80):
    """Row-by-row validation; invalid rows get a status message instead of a price. Returns (frame, summary)."""
    raw = raw.copy()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise InputValidationError([f"Missing required column(s): {', '.join(missing)}."])
    if len(raw) == 0:
        raise InputValidationError(["The file has no rows."])
    if len(raw) > MAX_BATCH_ROWS:
        raise InputValidationError([f"At most {MAX_BATCH_ROWS} rows per file (got {len(raw)})."])

    results, valid_idx, frames = [], [], []
    for i, r in raw.iterrows():
        status, notes = "OK", []
        try:
            make, model = str(r["make"]).strip(), str(r["model"]).strip()
            spec = assets.rules["models"].get(f"{make}|{model}")
            d = default_inputs(assets.rules, make, model) if spec else {}
            inp = {"make": make, "car_model": model}
            for src, dst in [("year", "year"), ("mileage", "mileage")]:
                inp[dst] = pd.to_numeric(r[src], errors="coerce")
            for src, dst in [("engine_capacity", "engine_capacity"), ("transmission", "transmission"),
                             ("engine_type", "engine_type"), ("city", "city"), ("variant", "variant")]:
                v = r.get(src)
                if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
                    inp[dst] = d.get(dst)
                    if spec and src != "variant":
                        notes.append(f"{src} defaulted")
                else:
                    num = pd.to_numeric(v, errors="coerce") if dst == "engine_capacity" else None
                    inp[dst] = (str(v).strip() if dst != "engine_capacity" or pd.isna(num) else num)   # text stays text so validation flags it
            errs, warns = validate_inputs(inp, assets.rules)
            if errs:
                status = "Error: " + " ".join(errs)
            else:
                valid_idx.append(len(results))
                frames.append(car_frame(inp, assets))
                notes += warns
        except Exception as exc:  # noqa: BLE001  (a malformed row must never stop the whole file)
            status = f"Error: could not read this row ({type(exc).__name__})."
        results.append({"status": status, "notes": "; ".join(notes)})

    out = raw.reset_index(drop=True).copy()
    for c in out.columns:
        out[c] = out[c].map(sanitize_cell)
    res = pd.DataFrame(results)
    out["estimated_price"], out["low"], out["high"] = np.nan, np.nan, np.nan
    if frames:
        pred = assets.model.predict(pd.concat(frames, ignore_index=True))
        lo, hi = assets.intervals[level].predict_interval(pred)
        out.loc[valid_idx, "estimated_price"] = (pred * adjustment).round(0)
        out.loc[valid_idx, "low"] = (lo * adjustment).round(0)
        out.loc[valid_idx, "high"] = (hi * adjustment).round(0)
    out["status"], out["notes"] = res["status"].map(sanitize_cell), res["notes"].map(sanitize_cell)
    summary = {"rows": len(out), "priced": int(out["estimated_price"].notna().sum()),
               "errors": int((~out["status"].eq("OK")).sum())}
    return out, summary


# ------------------------------------------------------------------ import cost
# Rules and rates live in config/import_duties.yaml with their sources and dates. Nothing below invents a rate.
def nev_levy_pct(engine_cc, fuel, levy):
    """New Energy Vehicles Adoption Levy (% of customs value plus duties and taxes). Electric cars pay none; the law gives no rate above 1,800 cc."""
    if fuel == "Electric" or engine_cc is None or pd.isna(engine_cc):
        return 0.0
    for band in levy["bands"]:
        if ("lt_cc" in band and engine_cc < band["lt_cc"]) or ("le_cc" in band and engine_cc <= band["le_cc"]):
            return float(band["pct"])
    return 0.0


def acd_default_pct(cd_pct, rule):
    """Additional customs duty follows the customs-duty slab: 2% in the 20% slab, 4% in the 25% and higher slabs (S.R.O. 1063(I)/2026)."""
    if cd_pct is None:
        return 0.0
    if cd_pct >= 25:
        return float(rule["slab25_plus_pct"])
    return float(rule["slab20_pct"]) if cd_pct >= 20 else 0.0


def fed_default_pct(engine_cc, rules):
    if engine_cc is None or pd.isna(engine_cc):
        return 0.0
    for r_ in rules:
        if engine_cc > r_["above_cc"] and ("up_to_cc" not in r_ or engine_cc <= r_["up_to_cc"]):
            return float(r_["pct"])
    return 0.0


CASCADE_KEYS = ["cd", "acd", "rd", "rd_extra", "fed", "st", "nev", "wht"]


def duty_cascade(customs_value_pkr, r):
    """Percentage duties on a customs value, in the order Customs applies them. r holds rates in percent for CASCADE_KEYS.
    Customs duty, additional customs duty and both regulatory duties are charged on the customs value; federal excise duty on the value
    plus those; sales tax on that plus the excise; the vehicle levy and the import income tax each on the value plus all duties and
    sales tax (neither includes the other). Returns the rows and the total of duties and taxes."""
    v = float(customs_value_pkr)
    if v < 0:
        raise InputValidationError(["The customs value cannot be negative."])
    for key in CASCADE_KEYS:
        if r.get(key) is None or r[key] < 0:
            raise InputValidationError([f"Rate '{key}' must be zero or more."])
    cd, acd, rd, rdx = (v * r[k_] / 100 for k_ in ("cd", "acd", "rd", "rd_extra"))
    fed_base = v + cd + acd + rd + rdx
    fed = fed_base * r["fed"] / 100
    st_base = fed_base + fed
    st = st_base * r["st"] / 100
    top_base = st_base + st
    nev, wht = top_base * r["nev"] / 100, top_base * r["wht"] / 100
    rows = [("Customs duty", r["cd"], v, cd), ("Additional customs duty", r["acd"], v, acd), ("Regulatory duty", r["rd"], v, rd),
            ("Regulatory duty on commercial used cars", r["rd_extra"], v, rdx), ("Federal excise duty", r["fed"], fed_base, fed),
            ("Sales tax", r["st"], st_base, st), ("Vehicle levy", r["nev"], top_base, nev), ("Import income tax", r["wht"], top_base, wht)]
    table = pd.DataFrame(rows, columns=["Item", "Rate %", "Base (PKR)", "Amount (PKR)"])
    return {"table": table, "taxes": cd + acd + rd + rdx + fed + st + nev + wht, "customs_value": v}


def tax_per_unit_value(r):
    """Duties and taxes per PKR of customs value (the cascade is linear in the value)."""
    return duty_cascade(1.0, r)["taxes"]


def used_car_import(make, engine_cc, fuel, model_year, ship_date, scheme, usd_pkr):
    """Duty and taxes for a used car sent by an overseas Pakistani (gift or transfer of residence), from the fixed US$ amounts.
    Every number comes from `scheme` (config/import_duties.yaml); raises InputValidationError when the car is outside what the
    table covers instead of guessing."""
    from datetime import date as _date
    errors = []
    if engine_cc is None or pd.isna(engine_cc):
        errors.append("Choose an engine size: the published duty depends on it.")
    if fuel == "Electric":
        errors.append("Electric vehicles are not covered by the fixed US$ table; use the commercial or new-car route with the percentage rates.")
    last = scheme["engine_classes"][-1]["max_cc"]
    if engine_cc and engine_cc > last:
        errors.append(f"The fixed US$ amounts stop at {last:,} cc: S.R.O. 771(I)/2023 withdrew the 1,301 to 1,800 cc rows from 1 July 2023. "
                      "Above that Customs assesses duty on the value of the car; use the commercial or new-car route and enter the rates.")
    if ship_date.year < int(model_year):
        errors.append("The shipment date is before the model year.")
    else:
        limit = _date(int(model_year) + 1 + scheme["max_car_age_years"], 1, 1)
        if ship_date > limit:
            errors.append(f"Cars must ship within {scheme['max_car_age_years']} years counted from 1 January of the year after they were made: "
                          f"a {int(model_year)} car had to ship by {limit:%d %B %Y}.")
    cls = next((c for c in scheme["engine_classes"] if engine_cc and engine_cc <= c["max_cc"]), None)
    if usd_pkr <= 0:
        errors.append("Exchange rate must be positive.")
    if errors:
        raise InputValidationError(errors)

    months = max(0, (ship_date.year - (int(model_year) + 1)) * 12 + (ship_date.month - 1))
    dep = min(scheme["depreciation_cap_pct"], months * scheme["depreciation_pct_per_month"])
    base_usd = float(cls["usd"])
    final_usd = base_usd * (1 - dep / 100)
    warnings = []
    if make not in scheme["asian_makes"]:
        warnings.append(f"{make} is not on the list of Asian makes used for this table; the amount may differ.")
    if fuel == "Hybrid":
        warnings.append("The FBR web page lists a 50% concession for hybrids, but that page also still lists amounts withdrawn in 2023, so "
                        "the concession is not applied here. Confirm with Customs.")
    rows = [{"Step": f"Fixed duty and taxes for up to {cls['max_cc']:,} cc", "US$": base_usd},
            {"Step": f"Age allowance: {months} full months at {scheme['depreciation_pct_per_month']:g}% per month ({dep:g}%)", "US$": final_usd - base_usd},
            {"Step": "Duty and taxes payable", "US$": final_usd}]
    return {"usd": final_usd, "pkr": final_usd * usd_pkr, "months": months, "depreciation_pct": dep,
            "table": pd.DataFrame(rows), "warnings": warnings}


def break_even_abroad(local_price, fixed_costs_pkr, margin_pct, pkr_per_unit, cif_factor=1.0):
    """The most you can pay abroad (in the foreign currency, shipping included) and still keep `margin_pct` of the local price.
    fixed_costs_pkr: duty (when it is a fixed amount) plus your own costs. cif_factor: PKR of landed cost added per PKR of
    price abroad (1.0 when duty is a fixed amount; 1 + the duty percentages when it is a cascade). Returns 0.0 when no
    positive price works."""
    if pkr_per_unit <= 0:
        raise InputValidationError(["Exchange rate must be positive."])
    if not (0 <= margin_pct < 100):
        raise InputValidationError(["Margin must be from 0 to under 100 percent."])
    if cif_factor <= 0:
        raise InputValidationError(["Duty factor must be positive."])
    budget = local_price * (1 - margin_pct / 100) - fixed_costs_pkr
    return max(0.0, budget / cif_factor / pkr_per_unit)
