import plotly.graph_objects as go
import streamlit as st
import ui

from carprice.appcore import comparable_summary, estimate, explain, validate_inputs

a = ui.assets()
adj, lvl = ui.settings()
ui.page_header("Price Estimator", "What a used car like yours is typically listed for in Pakistan, with a measured range and the reasons behind it.")

left, right = st.columns([5, 4], gap="large")
with left:
    with st.container(border=True):
        inp = ui.car_form("est", a)
    errors, warns = validate_inputs(inp, a.rules)
    ui.show_messages(errors, warns)

with right:
    ui.sticky_anchor()
    if errors:
        st.markdown('<p class="quiet">Your estimate appears here as soon as the details on the left are valid.</p>', unsafe_allow_html=True)
    else:
        e = estimate(inp, a, adjustment=adj, level=lvl)
        ui.plate(e["price"], f"about {ui.fmt_pkr(e['price'])}  |  {inp['make']} {inp['car_model']} {inp['year']}")
        ui.range_track(e["low"], e["price"], e["high"], lvl)
        ui.confidence_chip(e["confidence"], e["comparable"])
        if adj != 1.0:
            st.warning(f"Market adjustment x{adj:.2f} is applied. Without it the estimate is {ui.pkr(e['price_2022'])}.")
        st.caption(f"The {lvl}% range was calibrated on held-out Sep 2026 data (conformal prediction). It shows how far estimates "
                   "are typically off, not a guarantee for this car.")

if not errors:
    t1, t2 = st.tabs(["Why this price", "Similar listings"])
    with t1:
        ex = explain(inp, a, adjustment=adj)
        steps = ex["steps"]
        fig = go.Figure(go.Waterfall(
            orientation="v", measure=["absolute"] + ["relative"] * len(steps) + ["total"],
            x=["Average car"] + [f"{s['feature']}<br>{s['value']}".strip("<br>") for s in steps] + ["This car"],
            y=[ex["base_price"] / 1e6] + [s["effect_pkr"] / 1e6 for s in steps] + [0],
            connector={"line": {"color": "#9AA5AF"}},
            increasing={"marker": {"color": ui.GOOD}}, decreasing={"marker": {"color": ui.BAD}},
            totals={"marker": {"color": ui.INK}}))
        ui.style_fig(fig, 420)
        fig.update_layout(yaxis_title="Price (million PKR)", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("How much each feature moved the price compared with an average car (SHAP). It describes the model, not causes: "
                   "features that go together, such as year and mileage, share credit.")
        st.dataframe([{"Feature": s["feature"], "Value": s["value"], "Effect": f"{s['effect_pct']:+.1f}%",
                       "Effect (PKR)": f"{s['effect_pkr']:+,.0f}"} for s in steps], hide_index=True, width="stretch")
    with t2:
        c = comparable_summary(inp, a)
        if c["n"] == 0:
            st.info("No listings of this make and model within one model year are in the data.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric("Similar listings", f"{c['n']:,}")
            k2.metric("Median asking price", ui.fmt_pkr(c["median"] * adj))
            k3.metric("Middle half of listings", f"{ui.fmt_pkr(c['p25'] * adj)} to {ui.fmt_pkr(c['p75'] * adj)}")
            st.caption("Same make and model, model year within one year of your car, all other specifications mixed. "
                       "Only a summary is shown: individual third-party listings are not displayed.")
