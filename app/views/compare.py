import plotly.graph_objects as go
import streamlit as st
import ui

from carprice.appcore import estimate, explain, validate_inputs

a = ui.assets()
adj, lvl = ui.settings()
ui.page_header("Compare Cars", "Put two or three cars side by side.")

n = st.radio("Number of cars", [2, 3], horizontal=True)
defaults = [("Toyota", "Corolla"), ("Honda", "Civic"), ("Suzuki", "Cultus")]
cols = st.columns(n, gap="medium")
cars, results = [], []
for i, col in enumerate(cols):
    with col, st.container(border=True):
        st.markdown(f"**Car {i + 1}**")
        inp = ui.car_form(f"cmp{i}", a, *defaults[i], columns=1)
    cars.append(inp)
    errors, warns = validate_inputs(inp, a.rules)
    with col:
        ui.show_messages(errors, warns)
    results.append(None if errors else estimate(inp, a, adjustment=adj, level=lvl))

ok = [(i, c, r) for i, (c, r) in enumerate(zip(cars, results)) if r]
if len(ok) < 2:
    st.info("Fix the inputs so that at least two cars are valid to compare them.")
    st.stop()

st.subheader("Estimates")
labels = [f"Car {i + 1}: {c['make']} {c['car_model']} {c['year']}" for i, c, _ in ok]
fig = go.Figure(go.Bar(x=labels, y=[r["price"] / 1e6 for *_, r in ok], marker_color=ui.INK,
                       error_y={"type": "data", "symmetric": False,
                                    "array": [(r["high"] - r["price"]) / 1e6 for *_, r in ok],
                                    "arrayminus": [(r["price"] - r["low"]) / 1e6 for *_, r in ok]}))
fig.update_layout(height=380, yaxis_title=f"Price (million PKR), bars = {lvl}% range", margin={"t": 20, "b": 10})
ui.style_fig(fig)
st.plotly_chart(fig, width="stretch")
st.dataframe([{"Car": lb, "Estimate": ui.pkr(r["price"]), "Low": ui.pkr(r["low"]), "High": ui.pkr(r["high"]),
               "Mileage (km)": f"{c['mileage']:,}", "Engine (cc)": c["engine_capacity"], "Transmission": c["transmission"],
               "Confidence": r["confidence"]} for lb, (i, c, r) in zip(labels, ok)], hide_index=True, width="stretch")

st.subheader("What drives each price")
dcols = st.columns(len(ok))
for col, (i, c, _) in zip(dcols, ok):
    ex = explain(c, a, adjustment=adj, top=4)
    with col:
        st.markdown(f"**Car {i + 1}**")
        for s in ex["steps"][:4]:
            st.write(f"{s['feature']} {s['value']}: {s['effect_pct']:+.0f}%")
