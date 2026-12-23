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


st.title("Portfolio")
st.write("Holdings as weights (fractions or percent) or as share counts; a `CASH` row is cash. Edit the table, "
         "then **Build** to fetch prices and compute the portfolio's daily returns.")

presets = sorted(p.name for p in common.SAMPLES.glob("*.csv"))
uploads = st.session_state.get("uploads", {})  # the last valid upload: its name in the picker -> its text
source = st.selectbox("Portfolio to load", [*presets, *uploads], key="preset", **common.KEEP,
                      format_func=lambda n: common.SAMPLE_NAMES.get(n, n))
st.file_uploader("...or upload a holdings CSV: a `ticker` column plus `weight` or `shares`, at most 1 MB",
                 type="csv", key="upload", on_change=take_upload)
if error := st.session_state.pop("upload_error", None):
    st.error(error)
text = uploads[source] if source in uploads else (common.SAMPLES / source).read_text(encoding="utf-8")
try:
    holdings = portfolio.parse_holdings(text)
except ValueError as e:
    st.error(f"Holdings not read: {e}")
    st.stop()
shares = "shares" in holdings
edited = common.kept_editor(holdings, "holdings", f"editor:{source}:{hash(text)}", num_rows="dynamic", hide_index=True)

c1, c2, c3 = st.columns(3)
if shares:  # one key per unit: a dollar amount must not carry over as a weight (or back) when the preset changes
    cash = c1.number_input("Extra cash ($)", min_value=0.0, value=0.0, step=1_000.0, key="cash_usd",
                           **common.KEEP)
else:
    cash = c1.number_input("Extra cash (weight, as a fraction like the table's)", min_value=0.0, value=0.0, step=0.01,
                           key="cash_w", **common.KEEP,
                           help="Added to the holdings' weights, then all are rescaled to 100%: "
                                "0.10 next to weights summing to 1 gives 0.10 / 1.10 = 9.1% cash.")
value = c2.number_input("Portfolio value ($, sizes the hedge notional)", min_value=1.0, value=1_000_000.0,
                        step=10_000.0, key="value", **common.KEEP, disabled=shares,
                        help="Shares mode values the holdings at their last prices instead.")
proxy = c3.toggle("Fill short histories with the S&P 500 TR", value=False, key="proxy", **common.KEEP,
                  help="Tickers listed after the S&P 500 TR's first date take its returns before their first price.")

if st.button("Build", type="primary", key="build"):
    try:  # the editor's rows pass the same validation as an upload
        h = portfolio.parse_holdings(edited.dropna(how="all").to_csv(index=False))
        with st.spinner("Computing the portfolio's daily returns..."):
            common.load_portfolio(h, cash, value, proxy)
    except ValueError as e:
        st.error(f"Portfolio not built: {e}")
        st.stop()

if "portfolio" in st.session_state:
    p, core = st.session_state["portfolio"], st.session_state["core_r"]
    st.subheader("Loaded portfolio")
    c1, c2, c3 = st.columns(3)
    c1.metric("Sample start", f"{core.index[0]:%Y-%m-%d}")
    c2.metric("Sample end", f"{core.index[-1]:%Y-%m-%d}")
    c3.metric("Value", f"${p.value:,.0f}")
    weights = pd.Series(p.weights, name="weight").rename_axis("ticker").sort_values(ascending=False).to_frame()
    st.dataframe(weights.style.format("{:.1%}"))
    if st.session_state["proxied"]:
        common.note(f"S&P 500 TR returns stand in for {', '.join(st.session_state['proxied'])} before their first "
                    "price (proxy fill): those years are back-filled, not the holdings' own history.")
    st.caption("Next: **Diagnostics** for its crash exposure, **Candidates** to test safe havens.")
