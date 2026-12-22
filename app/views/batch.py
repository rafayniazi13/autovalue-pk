import pandas as pd
import streamlit as st
import ui

from carprice.appcore import (
    BATCH_COLUMNS,
    MAX_BATCH_ROWS,
    InputValidationError,
    batch_predict,
    batch_template,
)

a = ui.assets()
adj, lvl = ui.settings()
ui.page_header("Batch Prediction", f"Upload a CSV of cars (up to {MAX_BATCH_ROWS:,} rows) and download the estimates.")

st.markdown("**Columns:** `make`, `model`, `year`, `mileage` are required. `engine_capacity`, `transmission`, `engine_type`, "
            "`body_type`, `registration`, `assembled` are optional (the model's usual value is used and the row is noted). "
            "`equipment` is optional, items separated by `|`.")
st.download_button("Download CSV template", batch_template(a).to_csv(index=False), "batch_template.csv", "text/csv")

up = st.file_uploader("CSV file", type=["csv"])
if up is not None:
    if up.size > 2_000_000:
        st.error("The file is larger than 2 MB. Split it into smaller files.")
        st.stop()
    try:
        raw = pd.read_csv(up)
    except Exception:  # noqa: BLE001  (any parse failure gets the same friendly message)
        st.error("This file could not be read as a CSV. Check the delimiter (comma) and the encoding (UTF-8).")
        st.stop()
    try:
        out, s = batch_predict(raw, a, adjustment=adj, level=lvl)
    except InputValidationError as e:
        st.error(" ".join(e.errors))
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", s["rows"])
    c2.metric("Priced", s["priced"])
    c3.metric("Rows with problems", s["errors"])
    if adj != 1.0:
        st.warning(f"Market adjustment x{adj:.2f} is applied to every price.")
    front = [c for c in ["estimated_price", "low", "high", "status", "notes"]]
    st.dataframe(out[[c for c in out.columns if c not in front] + front], hide_index=True, width="stretch")
    st.download_button("Download results (CSV)", out.to_csv(index=False), "estimates.csv", "text/csv")
    st.caption(f"low and high form the {lvl}% range. Rows with errors get no price and a reason in 'status'.")
else:
    st.caption("Expected columns: " + ", ".join(BATCH_COLUMNS))
