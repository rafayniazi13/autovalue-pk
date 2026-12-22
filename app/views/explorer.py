import plotly.express as px
import streamlit as st
import ui

a = ui.assets()
df = a.df
ui.page_header("Market Explorer", "Interactive view of the Sep 2026 listings the model learned from (asking prices).", note=False)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    makes = c1.multiselect("Make", sorted(df["Make"].unique()), default=["Toyota", "Suzuki", "Honda"])
    years = c2.slider("Model year", int(df["Year"].min()), int(df["Year"].max()), (2005, int(df["Year"].max())))
    price = c3.slider("Price (million PKR)", 0.0, float(df["Price"].max() / 1e6), (0.0, 15.0), step=0.25)
    c4, c5 = st.columns(2)
    trans = c4.multiselect("Transmission", sorted(df["Transmission"].dropna().unique()), default=[])
    fuel = c5.multiselect("Fuel", sorted(df["Engine_Type"].dropna().unique()), default=[])

d = df[df["Year"].between(*years) & df["Price"].between(price[0] * 1e6, price[1] * 1e6)]
if makes:
    d = d[d["Make"].isin(makes)]
if trans:
    d = d[d["Transmission"].isin(trans)]
if fuel:
    d = d[d["Engine_Type"].isin(fuel)]

if d.empty:
    st.warning("No listings match these filters. Widen the filters.")
    st.stop()

k1, k2, k3 = st.columns(3)
k1.metric("Listings", f"{len(d):,}")
k2.metric("Median price", ui.fmt_pkr(d["Price"].median()))
k3.metric("Median mileage", f"{d['Mileage'].median():,.0f} km")

s = d.sample(min(len(d), 6000), random_state=0)
t1, t2, t3, t4 = st.tabs(["Price by year", "Price vs mileage", "By make", "Distribution"])
with t1:
    fig = px.scatter(s, x="Year", y="Price", color="Make", opacity=0.5, hover_data=["Car_Model", "Mileage", "Transmission"],
                     labels={"Price": "Price (PKR)"}, color_discrete_sequence=ui.SEQUENCE)
    st.plotly_chart(ui.style_fig(fig), width="stretch")
with t2:
    fig = px.scatter(s, x="Mileage", y="Price", color="Transmission", opacity=0.5, hover_data=["Make", "Car_Model", "Year"],
                     color_discrete_sequence=ui.SEQUENCE)
    st.plotly_chart(ui.style_fig(fig), width="stretch")
with t3:
    top = d.groupby("Make")["Price"].agg(["median", "count"]).sort_values("count", ascending=False).head(15).reset_index()
    fig = px.bar(top, x="Make", y="median", hover_data=["count"], labels={"median": "Median price (PKR)"}, color_discrete_sequence=[ui.INK])
    st.plotly_chart(ui.style_fig(fig), width="stretch")
with t4:
    fig = px.histogram(d, x="Price", nbins=60, labels={"Price": "Price (PKR)"}, color_discrete_sequence=[ui.INK])
    st.plotly_chart(ui.style_fig(fig), width="stretch")
st.caption("All prices are PakWheels asking prices collected on 28 September 2026.")
