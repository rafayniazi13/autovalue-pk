"""Pure, row-level parsers. No function here looks at more than one value, so none can leak."""
import re

import numpy as np
import pandas as pd

MULTI_MAKES = ["Mercedes Benz", "Land Rover", "Range Rover", "Alfa Romeo",
               "Rolls Royce", "Aston Martin", "Great Wall"]


def unwrap(x):
    """"['2018']" -> "2018"; "[]" -> NaN."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().strip("[]").strip().strip("'\"").strip()
    return s if s else np.nan


def parse_price(p):
    """'PKR 27.95 lacs' -> 2795000.0; crore = 1e7, lac/lakh = 1e5."""
    s = str(p).lower().replace(",", "")
    m = re.search(r"[\d.]+", s)
    if not m:
        return np.nan
    try:
        val = float(m.group())
    except ValueError:
        return np.nan
    if "crore" in s:
        return val * 1e7
    if "lac" in s or "lakh" in s:
        return val * 1e5
    return val


def parse_digits(x):
    """'35,218 km' -> 35218.0."""
    if pd.isna(x):
        return np.nan
    d = re.sub(r"[^\d]", "", str(x))
    return float(d) if d else np.nan


def split_name(name):
    """'Honda City 1.3 i-VTEC Prosmatec 2018' -> ('Honda', 'City'). Rule-based, see docs for known limits."""
    name = re.sub(r"\s+\d{4}$", "", str(name).strip())
    make, rest = None, ""
    for m in MULTI_MAKES:
        if name.lower().startswith(m.lower()):
            make, rest = m, name[len(m):].strip()
            break
    if make is None:
        parts = name.split()
        if not parts:
            return np.nan, np.nan
        make, rest = parts[0], " ".join(parts[1:])
    make = make.upper() if len(make) <= 3 else make.title()
    toks = rest.split()
    if not toks:
        return make, np.nan
    model = toks[0]
    if len(toks) > 1 and (len(toks[0]) == 1 or toks[0].lower() in {"land", "grand"}):
        model = toks[0] + " " + toks[1]
    return make, model
