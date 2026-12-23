"""InsurePort, the Streamlit app: does portfolio insurance raise the portfolio's geometric return?

Run from the repo root: streamlit run app/streamlit_app.py
Six pages under st.navigation, across the top bar. The Overview (the default) states the case study's answer from
committed files and needs no network. The live pages (Portfolio -> Diagnostics -> Candidates -> Stress lab) and
Methodology load the market panel, share the settings sidebar and open on a preloaded S&P 500 portfolio. They live in
views/, not pages/: Streamlit serves a folder of that name itself, without this file, until st.navigation has run once.
"""

from pathlib import Path

import streamlit as st

import common

st.set_page_config(page_title="InsurePort", page_icon=":material/umbrella:", layout="wide")
page = st.navigation([
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/portfolio.py", title="Portfolio"),
    st.Page("views/diagnostics.py", title="Diagnostics"),
    st.Page("views/candidates.py", title="Candidates"),
    st.Page("views/stress_lab.py", title="Stress lab"),
    st.Page("views/methodology.py", title="Methodology"),
], position="top")
st.html(Path(__file__).with_name("terminal.css"))
if page.title != "Overview" and common.settings_sidebar(optional=page.title == "Methodology"):
    common.preload()
page.run()
