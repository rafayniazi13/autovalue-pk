"""python -m carprice <clean|evaluate|sensitivity|audit|models|final|explain|drift|check|sanity|robust|all>"""
import argparse
import json
import sys

import pandas as pd

from carprice.audit import parse_audit
from carprice.cleaning import build_dataset
from carprice.config import load_config, resolve
from carprice.evaluate import dedup_sensitivity, run_evaluation

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)


def cmd_clean(cfg):
    df, info = build_dataset(cfg)
    out = resolve(cfg, "processed")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"raw rows {info['rows_raw']} -> after row rules {info['rows_after_row_rules']} -> "
          f"after dedup ({cfg['cleaning']['dedup']}) {info['rows_after_dedup']}")
    print(f"saved {out}")


def cmd_evaluate(cfg):
    result, summary, _ = run_evaluation(cfg)
    if "baseline_comparison" in result:
        print("\nBASELINE_V1 vs rebuilt pipeline (random 80/20 split, seed 42)")
        print(pd.DataFrame(result["baseline_comparison"]).to_string(index=False))
    for s in ["random", "grouped"]:
        print(f"\nHeadline single split ({s})")
        print(pd.DataFrame(result["headline_single_split"][s]).T.round(3).to_string())
    print("\nRepeated CV (mean/std)")
    cols = ["scheme", "model", "MAE_mean", "MAE_std", "R2_mean", "R2_std", "MedAPE_mean", "Within10_mean"]
    print(summary[cols].round(3).to_string(index=False))
    print(f"\nsaved reports/metrics.json, cv_summary.csv, cv_folds.csv, segments.csv  ({result['runtime_s']} s)")


def cmd_sensitivity(cfg):
    raw = pd.read_csv(resolve(cfg, "raw"))
    t = dedup_sensitivity(raw, cfg)
    t.to_csv(resolve(cfg, "reports") / "dedup_sensitivity.csv", index=False)
    print(t.round(4).to_string(index=False))


def cmd_models(cfg):
    from carprice.nested import run_phase2
    summary, conf, best = run_phase2(cfg)
    print(summary[["label", "MAE_mean", "MAE_std", "R2_mean", "MedAPE_mean", "Within10_mean",
                   "MAE_diff_vs_RF_default", "folds_better_than_RF"]].round(3).to_string())
    print(conf.round(3).to_string())
    print("best single model:", best)


def cmd_final(cfg):
    from carprice.final import train_final
    meta = train_final(cfg)
    print(json.dumps({k: meta[k] for k in ["model", "params", "trained_on_rows", "nested_cv"]}, indent=2))


def cmd_explain(cfg):
    from carprice.explain import run_explain
    imp = run_explain(cfg)
    print(imp.round(3).to_string())


def cmd_drift(cfg):
    from carprice.drift import run_drift
    res, by_age, by_make, seg = run_drift()
    print(json.dumps(res, indent=2, default=float))
    print(by_age.round(3).to_string())
    print(by_make.round(3).head(10).to_string())
    print(seg.round(3).to_string())


def cmd_check(cfg, file=None):
    from carprice.manual_check import run_manual_check
    res, out = run_manual_check(file)
    print(json.dumps(res, indent=2, default=float))
    print(out[[c for c in ["make", "model", "year", "price_pkr", "estimated_price", "low", "high", "status"] if c in out.columns]].to_string())


def cmd_sanity(cfg):
    from carprice.sanity import run_sanity
    print(json.dumps(run_sanity(), indent=2))


def cmd_robust(cfg):
    from carprice.robustness import run_robustness
    print(json.dumps(run_robustness(), indent=2))


def cmd_audit(cfg):
    print(json.dumps(parse_audit(cfg), indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="carprice")
    ap.add_argument("command", choices=["clean", "evaluate", "sensitivity", "audit", "models", "final", "explain", "drift", "check", "sanity", "robust", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--file", default="data/manual_check.csv", help="CSV for the check command")
    a = ap.parse_args(argv)
    global ARGS
    ARGS = a
    cfg = load_config(a.config)
    steps = {"clean": [cmd_clean], "evaluate": [cmd_evaluate], "sensitivity": [cmd_sensitivity], "audit": [cmd_audit], "models": [cmd_models], "final": [cmd_final], "explain": [cmd_explain], "drift": [cmd_drift], "sanity": [cmd_sanity], "robust": [cmd_robust], "check": [lambda c: cmd_check(c, ARGS.file)],
             "all": [cmd_clean, cmd_audit, cmd_evaluate, cmd_sensitivity]}[a.command]
    for s in steps:
        s(cfg)


if __name__ == "__main__":
    sys.exit(main())
