from datetime import date
from pathlib import Path

import streamlit as st
import ui
import yaml

from carprice.appcore import (
    CASCADE_KEYS,
    InputValidationError,
    acd_default_pct,
    break_even_abroad,
    duty_cascade,
    estimate,
    fed_default_pct,
    nev_levy_pct,
    tax_per_unit_value,
    used_car_import,
    validate_inputs,
)

a = ui.assets()
adj, lvl = ui.settings()
conf = yaml.safe_load((Path(ui.ROOT) / "config" / "import_duties.yaml").read_text(encoding="utf-8"))
scheme, fx, levy, pr = conf["overseas_scheme"], conf["fx"], conf["nev_levy"], conf["percent_routes"]
ROUTES = ["Overseas Pakistani: gift or transfer of residence (used car)", "Commercial import of a used car (any age)", "New car (percentage duties)"]

ui.page_header("Import Cost", "Is it worth importing this car? The model gives the local price; this page works out what you can pay abroad "
               "and what it costs once it is here.", note=False)
with st.expander("How this page works and what changed in 2026"):
    st.markdown(f"""
1. **Pick the car, the country you would buy it from and the import route.** The model estimates what a similar car sells for in Pakistan.
2. The page adds duty and taxes, converts currencies at the State Bank of Pakistan's published rates ({fx['date']}), and adds your own costs.
3. **You get two answers:** the most you can pay abroad and still break even, and the landed cost of the quote you have.

**What you type:** the price abroad. This project cannot look it up: there is no free dataset or service of foreign used-car prices, and foreign
marketplaces forbid automated collection. Copy it from the dealer, auction sheet or website you are using.

**The routes.** *Overseas Pakistanis* can send a used car as a gift or on transfer of residence (the personal baggage scheme ended on 15 Jan 2026):
fixed US$ duty by engine size, cars up to three years old, up to 1,300 cc. *Commercial importers* can bring in used cars of **any age** since
1 July 2026 and pay percentage duties, including an extra 30% regulatory duty. *New cars* pay percentage duties.
""")

left, right = st.columns([5, 4], gap="large")
with left:
    with st.container(border=True):
        inp = ui.car_form("imp", a, "Toyota", "Corolla", year_default=date.today().year - 2, mileage_default=15000)
        route = st.radio("Import route", ROUTES, key="imp_mode",
                         help="Which rules apply depends on who imports the car and how. Check the conditions below before relying on a figure.")
        countries = list(fx["countries"])
        country = st.selectbox("Country you would buy from", countries, index=0, key="imp_country")
        cur = fx["countries"][country]
        pkr_per_unit = st.number_input(f"PKR per 1 {cur}", min_value=0.0, value=float(fx["rates"][cur]), step=0.1, format="%.4f",
                                       key=f"imp_fx_{cur}", help=f"Default: State Bank of Pakistan, {fx['date']}. Edit it if your rate differs.")
        quote = st.number_input(f"Your quote abroad in {cur}, shipping included (optional)", min_value=0.0, value=0.0,
                                step=100000.0 if cur in ("JPY", "KRW") else 500.0, key=f"imp_quote_{cur}",
                                help="Leave at 0 to see only what you can afford to pay.")
        c1, c2 = st.columns(2)
        other = c1.number_input("Port, clearing, registration (PKR)", min_value=0.0, value=0.0, step=10000.0,
                                help="Your own estimate. Duty rules do not include these.")
        margin = c2.slider("Margin you want (% of local price)", 0, 30, 0, key="imp_margin",
                           help="0 means break even. Raise it to see what you can pay if you want to keep a profit.")
        ship = st.date_input("Shipment date", value=date.today(), help="Used for the age rules of the overseas Pakistani route.")
    errors, warns = validate_inputs(inp, a.rules)
    ui.show_messages(errors, warns)

duty_pkr, cif_factor, duty_note, duty_table, problem, lower_bound, rates = 0.0, 1.0, "", None, None, False, None
overseas = route == ROUTES[0]
cv_pct = 100.0
if overseas:
    try:
        usd_rate = float(fx["rates"]["USD"])
        r = used_car_import(inp["make"], inp["engine_capacity"], inp["engine_type"], inp["year"], ship, scheme, usd_rate)
        lv = nev_levy_pct(inp["engine_capacity"], inp["engine_type"], levy) / 100
        duty_pkr, duty_table = r["pkr"] * (1 + lv), r["table"]
        cif_factor = 1 + lv
        duty_note = f"US$ {r['usd']:,.0f} at PKR {usd_rate:,.2f} per US$ plus a {lv * 100:g}% vehicle levy"
        for w in r["warnings"]:
            st.warning(w)
    except InputValidationError as e:
        problem = e.errors
    with left, st.expander("Conditions of this route (not checked by the page)"):
        st.markdown("\n".join(f"- {c}" for c in scheme["conditions"]))
else:
    commercial = route == ROUTES[1]
    cc = inp["engine_capacity"]
    with left:  # noqa: SIM117
        with st.expander("Duty and tax rates", expanded=True):
            st.caption("Two rates depend on your car's tariff line and your tax status, so they are **not pre-filled**: enter customs duty "
                       "(Customs Tariff) and the import income tax (withholding). The others come from the notifications listed below the "
                       "result; each can be edited.")
            g1, g2 = st.columns(2)
            cd = g1.number_input("Customs duty % (your tariff line)", min_value=0.0, max_value=500.0, value=None, step=1.0, key="imp_cd",
                                 help="Find it in the Customs Tariff under heading 8703 for your engine size.")
            wht = g2.number_input("Import income tax % (withholding)", min_value=0.0, max_value=100.0, value=None, step=0.5, key="imp_wht",
                                  help="Section 148: depends on your filer status and the importer type.")
            acd_def = acd_default_pct(cd, pr["acd"])
            fed_def = fed_default_pct(cc, pr["fed_by_engine"])
            nev_def = nev_levy_pct(cc, inp["engine_type"], levy)
            h1, h2, h3 = st.columns(3)
            acd = h1.number_input("Additional customs duty %", min_value=0.0, max_value=100.0, value=acd_def, step=0.5, key=f"imp_acd_{acd_def}",
                                  help="2% in the 20% duty slab, 4% in the 25% and higher slabs (S.R.O. 1063(I)/2026).")
            rd = h2.number_input("Regulatory duty %", min_value=0.0, max_value=100.0, value=float(pr["regulatory_duty_general_pct"]), step=1.0,
                                 key="imp_rd", help="S.R.O. 1064(I)/2026: 8% on most passenger-car lines, 20% on 4x4 SUVs and all-terrain vehicles.")
            rdx = h3.number_input("Extra regulatory duty % (commercial used)", min_value=0.0, max_value=100.0,
                                  value=float(pr["commercial_used_extra_rd_pct"]) if commercial else 0.0, step=1.0, key=f"imp_rdx_{commercial}",
                                  help="S.R.O. 1065(I)/2026: 30% on commercial imports of used cars, in addition to regulatory duty.")
            k1, k2, k3 = st.columns(3)
            fed = k1.number_input("Federal excise duty %", min_value=0.0, max_value=200.0, value=fed_def, step=1.0, key=f"imp_fed_{fed_def}",
                                  help="Budget 2026-27: 30% for 2,000 to 3,000 cc and 40% above 3,000 cc (as reported by PakWheels). Edit if different.")
            stx = k2.number_input("Sales tax %", min_value=0.0, max_value=100.0, value=float(pr["sales_tax_pct"]), step=1.0, key="imp_st")
            nev = k3.number_input("Vehicle levy %", min_value=0.0, max_value=100.0, value=nev_def, step=0.5, key=f"imp_nev_{nev_def}",
                                  help="New Energy Vehicles Adoption Levy: 1% below 1,300 cc, 2% from 1,300 to 1,800 cc, none for electric cars.")
            cv_pct = st.number_input("Customs value as % of the price you pay", min_value=10.0, max_value=300.0, value=100.0, step=5.0, key="imp_cv",
                                     help="Customs may assess a value different from your invoice. 100 assumes they accept the price abroad.")
    lower_bound = cd is None or wht is None
    rates = dict(zip(CASCADE_KEYS, (cd or 0.0, acd, rd, rdx, fed, stx, nev, wht or 0.0), strict=True))
    cif_factor = 1 + cv_pct / 100 * tax_per_unit_value(rates)
    duty_note = f"each PKR paid abroad adds PKR {cif_factor - 1:.2f} of duties and taxes"
    if commercial:
        st.info("Since 1 July 2026 commercial importers are not limited to cars of a certain age. The car must still meet the safety and "
                "environmental standards of the Engineering Development Board.")

ceiling = 0.0
with right:
    ui.sticky_anchor()
    if errors:
        st.markdown('<p class="quiet">Fix the car details on the left to see the answer.</p>', unsafe_allow_html=True)
    else:
        e = estimate(inp, a, adjustment=adj, level=lvl)
        st.markdown(f'<p class="quiet">The model puts a similar car in Pakistan at <b>{ui.pkr(e["price"])}</b> '
                    f'({lvl}% range {ui.fmt_pkr(e["low"])} to {ui.fmt_pkr(e["high"])}).</p>', unsafe_allow_html=True)
        if problem:
            st.error("The duty cannot be worked out for this car on this route:\n\n" + "\n".join(f"- {m}" for m in problem))
            st.caption("Switch the import route above: commercial importers are not limited by age or engine size, and new cars have no age rule.")
        else:
            try:
                ceiling = break_even_abroad(e["price"], duty_pkr + other, margin, pkr_per_unit, cif_factor)
                lo_c = break_even_abroad(e["low"], duty_pkr + other, margin, pkr_per_unit, cif_factor)
                hi_c = break_even_abroad(e["high"], duty_pkr + other, margin, pkr_per_unit, cif_factor)
            except InputValidationError as err:
                st.error(" ".join(err.errors))
                st.stop()
            if lower_bound:
                st.warning("Customs duty or import income tax is still empty, so the duties are understated and the amount below is an "
                           "upper limit. Enter both rates on the left for a real figure.")
            if ceiling <= 0:
                st.warning("At this local price the duty and costs already exceed what the car sells for: no price abroad would "
                           "leave you the margin you asked for.")
            else:
                ui.plate(ceiling, f"most you can pay abroad ({cur}), about PKR {ceiling * pkr_per_unit:,.0f}",
                         head_left=f"{'Upper limit' if lower_bound else 'You can pay up to'} ({country})", head_right=cur)
                st.markdown(f'<p class="quiet">Using the {lvl}% range of local prices, between <b>{lo_c:,.0f}</b> and <b>{hi_c:,.0f}</b> {cur}. '
                            f'Duty and taxes: {duty_note}. Margin kept: {margin}%.</p>', unsafe_allow_html=True)
            if quote > 0:
                landed = quote * pkr_per_unit * cif_factor + duty_pkr + other
                diff = e["price"] - landed
                st.markdown("**Your quote**")
                m1, m2 = st.columns(2)
                m1.metric("Landed cost in Pakistan", ui.pkr(landed))
                m2.metric("Against the local price", f"{diff:+,.0f} PKR", help="Positive: the local price is above your landed cost.")
                ui.range_track(e["low"], e["price"], e["high"], lvl, asking=landed)
            else:
                st.caption("Enter your quote abroad on the left to see its landed cost.")

if not errors and not problem:
    st.subheader("How the cost is built")
    if overseas:
        st.dataframe(duty_table.style.format({"US$": "{:,.0f}"}), hide_index=True, width="stretch")
        st.caption(f"Sources: {scheme['source']}. Read on {scheme['retrieved']}. Levy: {levy['source']}. Exchange rates: {fx['source']}. "
                   "The levy is taken on the price abroad plus the duty. Rules change with notifications, so confirm with Customs before acting.")
    else:
        base_price = (quote if quote > 0 else max(ceiling, 0.0)) * pkr_per_unit
        shown = duty_cascade(base_price * cv_pct / 100, rates)["table"]
        st.caption(f"Worked at {'your quote' if quote > 0 else 'the break-even price'}: price abroad PKR {base_price:,.0f}, customs value "
                   f"PKR {base_price * cv_pct / 100:,.0f}.")
        st.dataframe(shown.style.format({"Rate %": "{:g}", "Base (PKR)": "{:,.0f}", "Amount (PKR)": "{:,.0f}"}), hide_index=True, width="stretch")
        with st.expander("Sources of the pre-filled rates"):
            st.markdown("\n".join(f"- {s}" for s in pr["sources"]) + f"\n- Exchange rates: {fx['source']}\n- Read on {pr['retrieved']}.")
        st.caption("The order of the calculation follows Customs practice as published in the notifications; confirm the final assessment "
                   "with a licensed clearing agent. Eligibility and import permits are not checked.")
st.caption("The local price is a Sep 2026 asking-price estimate for cars advertised in Pakistan (local or imported assembly mixed). It does not "
           "include dealer margin, the car's condition, or the time and risk of importing. This is an information tool, not advice. "
           "The model only knows makes and models sold in Pakistan, so a car that is not sold here cannot be priced.")
