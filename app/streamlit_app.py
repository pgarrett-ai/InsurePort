"""InsurePort, the Streamlit app: does portfolio insurance raise the portfolio's geometric return?

Run from the repo root: streamlit run app/streamlit_app.py
Six pages under st.navigation. The Overview (the default) states the case study's answer from committed files and
needs no network. The live pages (Portfolio -> Diagnostics -> Candidates -> Stress lab) and Methodology load the
market panel, share the settings sidebar and open on a preloaded S&P 500 portfolio. They live in views/, not
pages/: Streamlit serves a folder of that name itself, without this file, until st.navigation has run once.
"""

import streamlit as st

import common

page = st.navigation({
    "": [st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True)],
    "Live analysis": [
        st.Page("views/portfolio.py", title="Portfolio", icon=":material/account_balance_wallet:"),
        st.Page("views/diagnostics.py", title="Diagnostics", icon=":material/monitor_heart:"),
        st.Page("views/candidates.py", title="Candidates", icon=":material/shield:"),
        st.Page("views/stress_lab.py", title="Stress lab", icon=":material/science:"),
    ],
    "Reference": [st.Page("views/methodology.py", title="Methodology", icon=":material/menu_book:")],
})
live = page.title != "Overview"
# once per run: a second call in the Overview would flash the page wide on every slider move
st.set_page_config(page_title="InsurePort", page_icon=":material/umbrella:", layout="wide" if live else "centered")
if live and common.settings_sidebar(optional=page.title == "Methodology"):
    common.preload()
page.run()
