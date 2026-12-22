"""Crash test and latency of the application core, saved to reports/<profile>/robustness.json.

Every make and model the app offers is sent through estimate, explain, comparable summary, depreciation curve and the used-car import
calculation with edge years, extreme mileage and engine sizes. A failure is an exception the guards did not turn into a refusal."""
import json
import random
import statistics
import time
from datetime import date

import yaml

from carprice.appcore import (
    comparable_summary,
    default_inputs,
    depreciation_curve,
    estimate,
    explain,
    load_assets,
    used_car_import,
)
from carprice.config import resolve
from carprice.guards import InputValidationError, validate_inputs


def run_robustness(seed=42, per_model=8):
    a = load_assets()
    R = a.rules
    with open("config/import_duties.yaml", encoding="utf-8") as fh:
        scheme = yaml.safe_load(fh)["overseas_scheme"]
    rng = random.Random(seed)
    combos = refused = failures = 0
    failed, valid = [], []
    models = [(k, v) for k, v in R["models"].items() if v["n"] >= 3]
    for key, s in models:
        base = default_inputs(R, s["make"], s["model"])
        lo, hi = s["year_range"]
        years = [lo, (lo + hi) // 2, hi, lo - 1, hi + 1, rng.randint(lo, hi), rng.randint(lo, hi), hi]
        for y in years[:per_model]:
            inp = {**base, "year": y, "mileage": rng.choice([0, 1, 15000, 90000, 150000, 400000, 800000]),
                   "engine_capacity": rng.choice(s["cc_allowed"]) if s["cc_allowed"] else None}
            combos += 1
            errs, _ = validate_inputs(inp, R)
            if errs:
                refused += 1
                continue
            valid.append(inp)
            try:
                estimate(inp, a)
                explain(inp, a)
                comparable_summary(inp, a)
                depreciation_curve(inp, a)
                try:
                    used_car_import(inp["make"], inp["engine_capacity"], inp["engine_type"], inp["year"], date(2026, 12, 13), scheme, 276.0)
                except InputValidationError:
                    pass                                  # a refusal is the designed answer for cars the fixed table does not cover
            except Exception as e:                         # noqa: BLE001 - anything else is a defect
                failures += 1
                failed.append({"model": key, "year": y, "error": f"{type(e).__name__}: {e}"[:160]})
    est_ms, exp_ms = [], []
    for inp in rng.sample(valid, min(60, len(valid))):
        t = time.perf_counter()
        estimate(inp, a)
        est_ms.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        explain(inp, a)
        exp_ms.append((time.perf_counter() - t) * 1000)
    res = {"fuzz": {"models": len(models), "combinations": combos, "refused_by_guards": refused, "unexpected_failures": failures, "failures": failed[:10]},
           "latency": {"samples": len(est_ms), "estimate_ms_median": statistics.median(est_ms), "explain_ms_median": statistics.median(exp_ms)}}
    out = resolve(a.cfg, "reports")
    path = out / "robustness.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev.update(res)
    path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return res
