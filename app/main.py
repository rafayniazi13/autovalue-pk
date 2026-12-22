"""AutoValue PK app.  Run:  streamlit run app/main.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import ui

st.set_page_config(page_title="AutoValue PK", page_icon="🚗", layout="wide", initial_sidebar_state="collapsed")
ui.inject_css()

pages = {
    "Price": [
        st.Page("views/estimator.py", title="Price Estimator", default=True),
        st.Page("views/deal.py", title="Deal Analyzer"),
        st.Page("views/compare.py", title="Compare Cars"),
    ],
    "Market": [
        st.Page("views/explorer.py", title="Market Explorer"),
        st.Page("views/depreciation.py", title="Depreciation Curves"),
        st.Page("views/market_change.py", title="Market Change"),
    ],
    "Tools": [
        st.Page("views/batch.py", title="Batch Prediction"),
        st.Page("views/importcost.py", title="Import Cost"),
    ],
    "Model": [
        st.Page("views/performance.py", title="Model Performance"),
        st.Page("views/about.py", title="About and Limits"),
    ],
}
page = st.navigation(pages, position="top")
ui.app_header()
page.run()
