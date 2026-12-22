"""Parser quality audit for the rule-based Make / Car_Model split (hypothesis A10).
There is no ground-truth label, so this reports heuristic red flags plus a random sample
written to CSV for manual review. It does not claim an accuracy figure."""
import json

from carprice.cleaning import load_clean
from carprice.config import resolve


def parse_audit(cfg, sample_n=100):
    df = load_clean(cfg)
    mk, md = df["Make"].value_counts(), df["Car_Model"].value_counts()
    low = df.assign(k=df["Car_Model"].str.lower()).groupby("k")["Car_Model"].nunique()
    makes_as_models = sorted(set(mk.index) & set(md.index))
    rare_makes = mk[mk <= 3]
    rep = {
        "rows": len(df), "makes": len(mk), "models": len(md),
        "makes_under_20_rows": int((mk < 20).sum()), "models_under_20_rows": int((md < 20).sum()),
        "rows_in_models_under_20": int(df["Car_Model"].map(md).lt(20).sum()),
        "case_duplicate_models": sorted(m for m in low[low > 1].index),
        "makes_with_3_or_fewer_rows": {k: int(v) for k, v in rare_makes.items()},
        "rows_with_suspect_make": int(rare_makes.sum()),
        "names_that_are_both_a_make_and_a_model": makes_as_models,
    }
    out = resolve(cfg, "reports")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "parse_audit.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    df.sample(sample_n, random_state=cfg["seed"])[["NAME", "Make", "Car_Model"]].to_csv(
        out / "parse_audit_sample.csv", index=False)
    return rep
