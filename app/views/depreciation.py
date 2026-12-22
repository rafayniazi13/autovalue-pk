import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from carprice.appcore import depreciation_curve, validate_inputs

a = ui.assets()
adj, _ = ui.settings()
ui.page_header("Depreciation Curves", "How the price of a make and model changes with model year, as the model sees it (typical mileage for each year).")

with st.container(border=True):
    inp = ui.car_form("dep", a, year_mileage=False)
inp["year"] = a.rules["models"][f"{inp['make']}|{inp['car_model']}"]["year_range"][1]
inp["mileage"] = 0
errors, _ = validate_inputs({**inp, "mileage": 0}, a.rules)
if errors:
    ui.show_messages(errors, [])
    st.stop()

d = depreciation_curve(inp, a, adjustment=adj)
yr_min = st.slider("Show model years from", int(d["Year"].min()), int(d["Year"].max()) - 1, max(int(d["Year"].min()), 2005))
d = d[d["Year"] >= yr_min]
fig = go.Figure()
fig.add_trace(go.Scatter(x=d["Year"], y=d["Model price"] / 1e6, mode="lines+markers", name="Model estimate",
                         line={"color": ui.INK, "width": 3}))
obs = d.dropna(subset=["Observed median"])
fig.add_trace(go.Scatter(x=obs["Year"], y=obs["Observed median"] / 1e6, mode="markers", name="Observed median (Sep 2026 ads)",
                         marker={"size": [6 + min(c, 100) ** 0.5 * 2 for c in obs["Listings"]], "color": ui.AMBER, "opacity": 0.6},
                         hovertext=[f"{c} listings" for c in obs["Listings"]]))
fig.update_layout(height=430, xaxis_title="Model year", yaxis_title="Price (million PKR)", margin={"t": 20, "b": 10})
ui.style_fig(fig)
st.plotly_chart(fig, width="stretch")
t = d[["Year", "Typical mileage", "Model price", "Observed median", "Listings", "Price vs newest year (%)"]].copy()
t["Model price"] = t["Model price"].map("{:,.0f}".format)
t["Observed median"] = t["Observed median"].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
t["Price vs newest year (%)"] = t["Price vs newest year (%)"].round(0)
st.dataframe(t.sort_values("Year", ascending=False), hide_index=True, width="stretch")
st.caption("Model estimate = prediction for that year at the median mileage of that model's Sep 2026 listings. Red dots are "
           "observed median asking prices (shown only with 3 or more listings). Other specifications are held at the selected values.")
