"""Shared Streamlit helpers and the design system. All logic lives in carprice.appcore; this file only draws.

Design idea: the estimate is shown on a number plate, the one memorable element. Type is Bahnschrift (the DIN road-sign face
that ships with Windows) for headings and digits, the system UI font for text. Everything else is quiet: flat panels, hairlines,
one amber accent used only for the plate trim and keyboard focus.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from carprice.appcore import default_inputs, eligible_makes, eligible_models, load_assets

INK, STEEL, LINE, PAGE, AMBER = "#14181D", "#5B6670", "#DDE1E5", "#F4F5F7", "#F2B705"
GOOD, BAD = "#1F9D61", "#D64545"
SEQUENCE = [INK, "#3E7CB1", AMBER, "#7A8A99", GOOD, BAD]   # chart colours, in order

DATA_NOTICE = ("Estimates come from PakWheels asking prices collected on 28 September 2026. They describe that market, "
               "not a final sale price.")

CSS = f"""
<style>
:root {{ --ink:{INK}; --steel:{STEEL}; --line:{LINE}; --page:{PAGE}; --amber:{AMBER}; --good:{GOOD}; --bad:{BAD};
  --display: "Bahnschrift","DIN Alternate","Roboto Condensed","Arial Narrow",system-ui,sans-serif; }}
html, body, [class*="css"], .stApp {{ font-family:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,sans-serif; color:var(--ink); }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:rgba(244,245,247,.92); backdrop-filter:blur(6px); }}
.block-container {{ max-width:1160px; padding:4.4rem 2rem 4.5rem; }}

/* page header */
.pg-title {{ font-family:var(--display); font-weight:600; font-size:2.15rem; line-height:1.1; margin:.2rem 0 .35rem; letter-spacing:.005em; }}
.pg-sub {{ color:var(--steel); font-size:1.02rem; max-width:62ch; margin:0 0 .9rem; line-height:1.5; }}
.data-note {{ display:inline-block; color:var(--steel); font-size:.84rem; border:1px solid var(--line); background:#fff; border-radius:999px; padding:3px 12px; margin-bottom:1.1rem; }}
h2, h3, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3 {{ font-family:var(--display); font-weight:600; letter-spacing:.005em; }}

/* app bar */
.brand {{ font-family:var(--display); font-weight:700; font-size:1.25rem; letter-spacing:.02em; padding-top:.35rem; }}
.brand span {{ color:var(--steel); font-weight:400; font-size:.95rem; margin-left:.6rem; }}

/* panels */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:#fff; border:1px solid var(--line) !important; border-radius:10px; box-shadow:none; }}
[data-testid="stMetric"] {{ padding:.2rem 0; }}
[data-testid="stMetricLabel"] p {{ color:var(--steel); font-size:.88rem; }}
[data-testid="stMetricValue"] {{ font-family:var(--display); font-weight:600; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:8px; }}
.stButton > button, .stDownloadButton > button {{ border-radius:8px; font-weight:600; border:1px solid var(--ink); }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}

/* the number plate: the one memorable element */
.plate {{ background:#fff; border:3px solid var(--ink); border-radius:14px; overflow:hidden; box-shadow:0 0 0 3px #fff, 0 0 0 5px var(--ink); margin:5px 5px 18px; }}
.plate-head {{ background:var(--ink); color:var(--amber); font-family:var(--display); font-size:.9rem; padding:6px 16px; display:flex; justify-content:space-between; gap:1rem; }}
.plate-num {{ font-family:var(--display); font-weight:700; font-size:clamp(2.1rem,4.6vw,3.3rem); letter-spacing:.04em; text-align:center; padding:16px 10px 0; font-variant-numeric:tabular-nums; line-height:1.1; }}
.plate-sub {{ text-align:center; color:var(--steel); font-size:.95rem; padding:4px 12px 16px; }}

/* range track */
.track-wrap {{ margin:8px 4px 6px; }}
.track {{ position:relative; height:10px; background:#E3E7EB; border-radius:6px; margin:30px 0 30px; }}
.band {{ position:absolute; top:0; bottom:0; background:var(--ink); border-radius:6px; }}
.tick {{ position:absolute; top:-7px; width:4px; height:24px; background:var(--amber); border-radius:2px; transform:translateX(-50%); }}
.flag {{ position:absolute; top:-30px; transform:translateX(-50%); font-size:.78rem; color:var(--steel); white-space:nowrap; }}
.ask {{ position:absolute; top:-7px; width:4px; height:24px; background:var(--bad); border-radius:2px; transform:translateX(-50%); }}
.ask-flag {{ position:absolute; top:22px; transform:translateX(-50%); font-size:.78rem; color:var(--bad); white-space:nowrap; font-weight:600; }}
.ends {{ display:flex; justify-content:space-between; font-size:.88rem; color:var(--steel); }}
.ends b {{ color:var(--ink); }}

/* chips and verdict */
.chip {{ display:inline-block; padding:2px 11px; border-radius:999px; font-size:.82rem; font-weight:600; }}
.chip-High {{ background:#DDF3E6; color:#13633D; }} .chip-Medium {{ background:#FCF0C4; color:#7A5A00; }} .chip-Low {{ background:#FBE0E0; color:#8E2323; }}
.verdict {{ border-radius:12px; padding:16px 20px; background:#fff; border:2px solid var(--ink); }}
.verdict .v {{ font-family:var(--display); font-weight:700; font-size:1.9rem; line-height:1.15; }}
.verdict .d {{ color:var(--steel); margin-top:.3rem; }}
.v-good {{ border-color:var(--good); }} .v-good .v {{ color:#13633D; }}
.v-bad {{ border-color:var(--bad); }} .v-bad .v {{ color:#8E2323; }}
.quiet {{ color:var(--steel); font-size:.92rem; }}

/* sticky result column on wide screens */
@media (min-width: 992px) {{ div[data-testid="stColumn"]:has(.sticky-anchor) {{ position:sticky; top:4.2rem; align-self:flex-start; }} }}
/* phones and small tablets */
@media (max-width: 768px) {{
  .block-container {{ padding:4rem .9rem 3rem; }}
  .pg-title {{ font-size:1.7rem; }}
  .data-note {{ border-radius:12px; display:block; }}
  .plate {{ margin:4px 4px 14px; }}
  .verdict .v {{ font-size:1.5rem; }}
  /* on a phone the result comes first, then the inputs */
  div[data-testid="stHorizontalBlock"]:has(.sticky-anchor) {{ flex-wrap:wrap-reverse; }}
}}
:focus-visible {{ outline:3px solid var(--amber) !important; outline-offset:2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; scroll-behavior:auto !important; }} }}
</style>
"""


@st.cache_resource(show_spinner="Loading model...")
def assets():
    return load_assets()


def fmt_pkr(v):
    return f"{v / 1e7:.2f} crore" if v >= 1e7 else f"{v / 1e5:.2f} lacs"


def pkr(v):
    return f"PKR {v:,.0f}"


def settings():
    """(market adjustment factor, interval level in %). Set in the Settings menu; defaults when a page runs alone."""
    return float(st.session_state.get("adj", 1.0)), int(st.session_state.get("lvl", 80))


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def app_header():
    """Brand line and the Settings menu, shown above every page."""
    left, right = st.columns([5, 1.3], vertical_alignment="center")
    left.markdown('<div class="brand">AutoValue PK<span>used car prices, Pakistan</span></div>', unsafe_allow_html=True)
    with right.popover("Settings", use_container_width=True):
        st.slider("Market adjustment factor (what-if)", 0.5, 3.0, 1.0, 0.05, key="adj",
                  help="Multiplies every price shown. 1.00 is the Sep 2026 market as the model learned it. "
                       "This is your own assumption, not something the model learned.")
        if st.session_state.get("adj", 1.0) != 1.0:
            st.warning("Adjustment is active: prices are scaled by your factor.")
        st.radio("Range shown", [80, 90], horizontal=True, key="lvl", format_func=lambda v: f"{v}%",
                 help="Share of similar cars whose true price falls inside the range.")


def page_header(title, sub=None, note=True):
    st.markdown(f'<h1 class="pg-title">{title}</h1>' + (f'<p class="pg-sub">{sub}</p>' if sub else ""), unsafe_allow_html=True)
    if note:
        data_note()


def data_note():
    st.markdown(f'<span class="data-note">{DATA_NOTICE}</span>', unsafe_allow_html=True)


def plate(price, sub, head_left="Estimated asking price", head_right="PKR"):
    st.markdown(f'<div class="plate"><div class="plate-head"><span>{head_left}</span><span>{head_right}</span></div>'
                f'<div class="plate-num">{price:,.0f}</div><div class="plate-sub">{sub}</div></div>', unsafe_allow_html=True)


def range_track(low, mid, high, level, asking=None):
    """Horizontal range: dark band = the likely range, amber tick = estimate, red tick = asking price."""
    vals = [low, mid, high] + ([asking] if asking else [])
    lo, hi = min(vals) * 0.9, max(vals) * 1.06

    def pos(v):
        return (v - lo) / (hi - lo) * 100

    ask = ""
    if asking:
        ask = f'<div class="ask" style="left:{pos(asking):.1f}%"></div><div class="ask-flag" style="left:{pos(asking):.1f}%">Asking {fmt_pkr(asking)}</div>'
    st.markdown(
        f'<div class="track-wrap"><div class="track"><div class="band" style="left:{pos(low):.1f}%;width:{pos(high) - pos(low):.1f}%"></div>'
        f'<div class="tick" style="left:{pos(mid):.1f}%"></div><div class="flag" style="left:{pos(mid):.1f}%">Estimate</div>{ask}</div>'
        f'<div class="ends"><span>{level}% range <b>{fmt_pkr(low)}</b></span><span><b>{fmt_pkr(high)}</b></span></div></div>',
        unsafe_allow_html=True)


def confidence_chip(level, n):
    st.markdown(f'<span class="chip chip-{level}">{level} confidence</span> '
                f'<span class="quiet">based on {n:,} comparable listings</span>', unsafe_allow_html=True)


def sticky_anchor():
    st.markdown('<span class="sticky-anchor"></span>', unsafe_allow_html=True)


def style_fig(fig, height=None):
    """One chart look everywhere: quiet grid, system font, ink-first colour order."""
    fig.update_layout(
        font={"family": "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif", "size": 13, "color": INK},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SEQUENCE, margin={"t": 24, "b": 10, "l": 10, "r": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0}, hoverlabel={"font_family": "Segoe UI"})
    fig.update_xaxes(gridcolor="#E7EAED", zerolinecolor="#C9CFD5", linecolor="#C9CFD5")
    fig.update_yaxes(gridcolor="#E7EAED", zerolinecolor="#C9CFD5", linecolor="#C9CFD5")
    if height:
        fig.update_layout(height=height)
    return fig


def _cc_label(v):
    return "Unknown / not applicable" if v is None else f"{v} cc"


def car_form(prefix, a, make="Toyota", model="Corolla", year_mileage=True, columns=2, year_default=None, mileage_default=None):
    """Draw the vehicle inputs and return the input dict. Widget keys include make/model so that
    switching model resets the fields to that model's defaults."""
    rules = a.rules
    makes = eligible_makes(rules)
    cols = st.columns(columns)
    mk = cols[0].selectbox("Make", makes, index=makes.index(make) if make in makes else 0, key=f"{prefix}_make")
    models = eligible_models(rules, mk)
    md = cols[-1].selectbox("Model", models, index=models.index(model) if model in models and mk == make else 0,
                            key=f"{prefix}_model_{mk}")
    spec = rules["models"][f"{mk}|{md}"]
    d = default_inputs(rules, mk, md)
    k = f"{prefix}_{mk}_{md}"
    lo, hi = spec["year_range"]
    st.caption(f"{spec['n']} listings in the data, model years {lo} to {hi}. Only specifications seen for this model can be chosen.")
    inp = dict(d)
    variants = [""] + spec["variants"]
    inp["variant"] = st.selectbox("Variant", variants, key=f"{k}_var", format_func=lambda v: v or "(not specified)",
                                  index=variants.index(d["variant"]) if d["variant"] in variants else 0,
                                  help="Trim or version as written in the ad. Leave unspecified if unsure.")
    if year_mileage:
        c1, c2 = st.columns(2)
        inp["year"] = c1.number_input("Model year", min_value=lo, max_value=hi, value=min(max(int(year_default or d["year"]), lo), hi), step=1, key=f"{k}_yr")
        inp["mileage"] = c2.number_input("Mileage (km)", min_value=0, max_value=500000, value=int(d["mileage"] if mileage_default is None else mileage_default),
                                         step=1000, key=f"{k}_km")
    c3, c4 = st.columns(2)
    cc_opts = spec["cc_allowed"] + [None]
    inp["engine_capacity"] = c3.selectbox("Engine size", cc_opts, key=f"{k}_cc", format_func=_cc_label,
                                          index=cc_opts.index(d["engine_capacity"]) if d["engine_capacity"] in cc_opts else len(cc_opts) - 1)
    inp["transmission"] = c4.selectbox("Transmission", spec["transmissions"], key=f"{k}_tr",
                                       index=spec["transmissions"].index(d["transmission"]))
    c5, c6 = st.columns(2)
    inp["engine_type"] = c5.selectbox("Fuel", spec["engine_types"], key=f"{k}_et",
                                      index=spec["engine_types"].index(d["engine_type"]))
    cities = rules["cities"]
    inp["city"] = c6.selectbox("City of the ad", cities, key=f"{prefix}_city", index=cities.index(d["city"]))
    return inp


def show_messages(errors, warnings):
    for w in warnings:
        st.warning(w)
    if errors:
        st.error("Please fix before estimating:\n\n" + "\n".join(f"- {e}" for e in errors))
