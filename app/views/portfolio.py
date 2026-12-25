"""Portfolio page: holdings from a sample, the editor or a CSV upload (weights or shares), built into session state
(portfolio, core_r, proxied) by common.load_portfolio. The upload joins the samples in the picker, so it and the
edited table are still there after a page switch."""

import pandas as pd
import streamlit as st

import common
from insureport import portfolio


def take_upload() -> None:
    """The uploader's callback: a valid file becomes the picked portfolio, a bad one leaves the table alone."""
    f = st.session_state["upload"]
    if f is None:
        return
    try:
        text = common.read_upload(f)
        portfolio.parse_holdings(text)
    except ValueError as e:
        st.session_state["upload_error"] = f"{f.name} not read: {e}"
        return
    st.session_state["uploads"] = {f"Uploaded: {f.name}": text}
    st.session_state["preset"] = f"Uploaded: {f.name}"


strip = common.page_strip("Portfolio")  # with the loaded portfolio's figures, once Build below has run
left, loaded = st.columns([3, 2])
with left:
    picked = common.panel("Holdings", "Weights (fractions or percent) or share counts. A `CASH` row is cash. Edit any cell, "
                          "or add a row at the bottom.")
presets = sorted(p.name for p in common.SAMPLES.glob("*.csv"))
uploads = st.session_state.get("uploads", {})  # the last valid upload: its name in the picker -> its text
with picked:
    source = st.selectbox("Preset", [*presets, *uploads], key="preset", **common.KEEP,
                          format_func=lambda n: common.SAMPLE_NAMES.get(n, n))
    st.file_uploader("Upload CSV", type="csv", key="upload", on_change=take_upload,
                     help="A `ticker` column plus `weight` or `shares`, at most 1 MB.")
    if error := st.session_state.pop("upload_error", None):
        st.error(error)
text = uploads[source] if source in uploads else (common.SAMPLES / source).read_text(encoding="utf-8")
try:
    holdings = portfolio.parse_holdings(text)
except ValueError as e:
    st.error(f"Holdings not read: {e}")
    st.stop()
shares = "shares" in holdings
with picked:
    edited = common.kept_editor(holdings, "holdings", f"editor:{source}:{hash(text)}", num_rows="dynamic",
                                hide_index=True, row_height=24)
    c1, c2 = st.columns(2, vertical_alignment="bottom")
if shares:  # one key per unit: a dollar amount must not carry over as a weight (or back) when the preset changes
    cash = c1.number_input("Extra cash ($)", min_value=0.0, value=0.0, step=1_000.0, key="cash_usd",
                           **common.KEEP)
else:
    cash = c1.number_input("Extra cash (weight)", min_value=0.0, value=0.0, step=0.01,
                           key="cash_w", **common.KEEP,
                           help="A fraction, added to the holdings' weights before all are rescaled to 100%: "
                                "0.10 next to weights that add up to 1 gives 0.10 / 1.10 = 9.1% cash.")
value = c2.number_input("Portfolio value ($)", min_value=1.0, value=1_000_000.0,
                        step=10_000.0, key="value", **common.KEEP, disabled=shares,
                        help="Sizes the index puts on the Diagnostics page. Share counts are valued at their last "
                             "prices instead.")
proxy = picked.toggle("Fill short histories", value=False, key="proxy", **common.KEEP,
                      help="A holding listed after the sample starts takes the S&P 500 TR's returns until its first price.")

if picked.button("Build portfolio", type="primary", key="build"):
    try:  # the editor's rows pass the same validation as an upload
        h = portfolio.parse_holdings(edited.dropna(how="all").to_csv(index=False))
        with st.spinner("Building..."):
            common.load_portfolio(h, cash, value, proxy)
    except ValueError as e:
        st.error(f"Portfolio not built: {e}")
        st.stop()

if "portfolio" in st.session_state:
    p, core = st.session_state["portfolio"], st.session_state["core_r"]
    if len(shown := common.window(core)) >= common.MIN_DAYS:
        common.portfolio_line(strip, p, shown)
    with loaded, common.panel("Loaded portfolio"):
        st.metric("Value", f"${p.value:,.0f}")
        weights = pd.Series(p.weights, name="weight").rename_axis("ticker").sort_values(ascending=False).reset_index()
        common.table(weights.style.format({"weight": "{:.1%}"}), "ticker")
        if st.session_state["proxied"]:
            st.caption(f"S&P 500 as proxy: {', '.join(st.session_state['proxied'])}", help=(
                "Its returns stand in before each holding's first price. Those years are not the holdings' own history."))
