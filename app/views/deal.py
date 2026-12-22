import streamlit as st
import ui

from carprice.appcore import classify_deal, estimate, validate_inputs

a = ui.assets()
adj, lvl = ui.settings()
ui.page_header("Deal Analyzer", "Is an asking price low, fair or high compared with what the model expects for the same car?")

left, right = st.columns([5, 4], gap="large")
with left:
    with st.container(border=True):
        inp = ui.car_form("deal", a)
        asking = st.number_input("Asking price (PKR)", min_value=50_000, max_value=100_000_000, value=2_500_000,
                                 step=50_000, key="deal_ask")
    errors, warns = validate_inputs(inp, a.rules)
    ui.show_messages(errors, warns)

with right:
    ui.sticky_anchor()
    if errors:
        st.markdown('<p class="quiet">The verdict appears as soon as the car details are valid.</p>', unsafe_allow_html=True)
    else:
        e = estimate(inp, a, adjustment=adj, level=lvl)
        d = classify_deal(asking, e)
        st.markdown(f'<div class="verdict v-{d["kind"]}"><div class="v">{d["label"]}</div>'
                    f'<div class="d">Asking price is {d["diff_pct"]:+.1f}% ({d["gap_pkr"]:+,.0f} PKR) against the estimate of {ui.pkr(e["price"])}.</div></div>',
                    unsafe_allow_html=True)
        ui.range_track(e["low"], e["price"], e["high"], lvl, asking=asking)
        st.caption("Below the range reads as underpriced, above it as overpriced, inside it as fair (within 5% of the estimate is plain "
                   "'Fair'). A very low price can also point to something the model cannot see, such as an accident, missing papers or "
                   "the car's condition. Check the car before acting on this.")
