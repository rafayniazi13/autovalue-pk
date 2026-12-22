import json
from pathlib import Path

import pandas as pd
import streamlit as st
import ui

R = Path(ui.ROOT) / "reports" / "sep2026"
ui.page_header("Market Change: 2022 to 2026", "Measured from the two PakWheels snapshots. Nothing here is assumed or taken from an outside price index.", note=False)

p = R / "drift.json"
if not p.exists():
    st.info("Run `python -m carprice drift` to generate this page's numbers.")
    st.stop()
d = json.loads(p.read_text(encoding="utf-8"))
c, o, ref = d["cohort_coarse"], d["old_model_on_2026"], d["old_model_2022_reference"]

st.subheader("1. How much did asking prices move?")
k1, k2, k3 = st.columns(3)
k1.metric("Typical price ratio 2026 / 2022", f"{c['weighted_geo_mean_ratio']:.2f}x",
          help="Same make, model and model year, listing-weighted average of cohort median ratios.")
k2.metric("Middle half of cohorts", f"{c['p25_ratio']:.2f}x to {c['p75_ratio']:.2f}x")
k3.metric("Cohorts compared", f"{c['cohorts']}", f"{c['listings_2026']:,} listings in 2026", delta_color="off")
st.caption("A 'cohort' is one make, model and model year with at least 10 listings in both snapshots. A 2018 car is four years "
           "older in 2026 than in 2022, so the ratio is the price of that model year today versus in 2022. Cohorts mix trims.")
l, r = st.columns(2)
a, m = R / "drift_cohort_by_age.csv", R / "drift_cohort_by_make.csv"
if a.exists():
    l.markdown("**By model-year group**")
    l.dataframe(pd.read_csv(a).round(2), hide_index=True, width="stretch")
if m.exists():
    r.markdown("**By make (at least 100 listings)**")
    r.dataframe(pd.read_csv(m).round(2), hide_index=True, width="stretch")
if (R / "drift_ratio.png").exists():
    st.image(str(R / "drift_ratio.png"))
st.warning("Prices did not move equally. Cheaper and older cars, and some makes, rose much more than newer or other makes. "
           "A single market-adjustment number cannot be right for every car, which is why the app uses a model trained on 2026 data.")

st.subheader("2. How wrong is the old 2022 model today?")
st.caption("The deployed May 2022 model predicts the 2026 listings (model years up to 2022, where it can be applied).")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Median error", f"{o['MedAPE']:.0f}%", f"{ref['MedAPE']:.1f}% on its own 2022 data", delta_color="off")
k2.metric("Within +/-10%", f"{o['Within10']:.0f}% of cars")
k3.metric("Under-predicted", f"{o['share_underpredicted'] * 100:.0f}% of cars")
k4.metric("Actual / predicted", f"{o['median_ratio_actual_over_pred']:.2f}x")
st.caption(f"{o['n_rows']:,} listings. Missing 2022 features (assembly, body type, equipment) were filled with each model's usual value, "
           "which adds a little noise but cannot explain a gap this large.")
if (R / "drift_old_model_ratio.png").exists():
    st.image(str(R / "drift_old_model_ratio.png"))
