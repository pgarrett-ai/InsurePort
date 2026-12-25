"""Methodology page: how a haven is tested and options are priced, in short (METHODOLOGY.md, linked, has the formulas
and sources), the pricer's validation table against Cboe PPUT / PPUT3M / CLL with the replication charts, the data
coverage of the market panel and the disclosures."""

import numpy as np
import pandas as pd
import streamlit as st

import common
from insureport import charts, replicate

SOURCES = {"spx": "Yahoo ^GSPC close", "spx_open": "Yahoo ^GSPC open", "spxtr": "Yahoo ^SP500TR", "vix": "Cboe VIX",
           "vix9d": "Cboe VIX9D", "vix3m": "Yahoo ^VIX3M", "vix6m": "Cboe VIX6M", "vix1y": "Cboe VIX1Y",
           "skew": "Cboe SKEW", "rf": "FRED DTB3", "q": "derived: S&P 500 TR vs price, trailing year",
           "mom12": "derived: the trend signal, 12-month S&P 500 TR over T-bills", "pput": "Cboe PPUT",
           "cll": "Cboe CLL", "vxth": "Cboe VXTH"}
VALIDATION = {  # column: (label, format, info)
    "window_start": ("from", "{:%Y-%m-%d}", None), "window_end": ("to", "{:%Y-%m-%d}", None),
    "n_months": ("months", "{:.0f}", None),
    "te": ("tracking error", "{:.2%}", "How far the copy's monthly returns stray from the index's, as a yearly rate."),
    "dcagr": ("CAGR vs the index", "{:+.2%}", "Below 0, the copy grows more slowly: the model overcharges for the options."),
    "corr": ("hedge P&L correlation", "{:.3f}", "Of the options' part of the return alone, without the S&P 500's."),
    "dmaxdd": ("max drawdown vs the index", "{:+.1%}", None),
    "te_roll": ("tracking error, roll days", "{:.2%}", None), "te_nonroll": ("tracking error, other days", "{:.2%}", None)}
PASS_FAIL = {"PASS": charts.STATUS["cost-effective (robust)"], "FAIL": charts.STATUS["not cost-effective"]}
METHOD = {  # term: rule
    "Pass": "Growth rises over the sample and in the median resampled 25 years",
    "Fragile": "Passes, but fails at least one robustness check",
    "Fail": "No gain over the sample, or none in the median 25 years",
    "Too short": "Under 10 years of history, or no crash",
    "Best weight": "The weight with the highest compound growth, picked in hindsight",
    "Benchmark": "Less equity: a T-bill mix with the same max drawdown",
    "Funding": "Weight w in the haven, from selling holdings or from borrowing",
    "Rebalance": "Back to weight w on the haven's calendar or the sidebar's",
    "Option prices": "Black-Scholes-Merton on VIX and SKEW, a spread on every trade",
    "Purchases": "A quarter of the budget weekly; Deep OTM and TAIL proxy monthly",
    "Crash sales": "Universa-style puts: in fifths from half-way to the strike"}
WRITE_UP = "[Full write-up: formulas, data, sources](https://github.com/pgarrett-ai/InsurePort/blob/main/METHODOLOGY.md)"
DISCLOSURES = """
- **Modelled option prices are not traded prices.** Far puts can be 20% off in a given year.
- **Crash sales** trade at that day's close. Selling a day late costs part of the gain.
- **Best weights are picked in hindsight,** on the history they are scored on.
- **Roll-day luck** changes option results by itself.
- **Survivors only:** today's holdings are ones that lasted.
- **Not modelled:** taxes, margin, contract sizes, market impact, loans at other than T-bills + 0.5%.
- **Data:** Yahoo Finance (personal use), Cboe, FRED. Index names are their owners' trademarks.
- **Universa's figures** are self-reported and hypothetical.
- **Not investment advice.** Not affiliated with Universa Investments, Cboe or Cambria. GPL-3.0.
"""

common.page_strip("Methodology")
with common.panel("How a haven is judged"):
    st.table(pd.DataFrame({"rule": METHOD}).rename_axis("term"))
    st.markdown(WRITE_UP)

model = common.panel("Option model vs real indices", (
    "The model copies three Cboe option indices it was not fitted to. A copy passes when all three are within "
    "their limits: " + "; ".join(f"{k}: tracking error {t['te']:.1%}, CAGR gap {t['dcagr']:.2%}, correlation {t['corr']:.2f} "
                                 "or more" for k, t in replicate.TOLERANCE.items())
    + f". Trades fill as Cboe's do: at the closing mid price plus {replicate.FILL_ADD:g} index points per option through "
    "2015, at the mid after."))
try:
    s, mkt = common.settings(), common.market()
except RuntimeError:  # the sidebar has said why
    model.info("No market data: checks and coverage not shown")
    common.panel("Disclosures").markdown(DISCLOSURES)
    st.stop()
try:
    with model, st.spinner("Checking the option model..."):
        v = common.validation_cached(s["m"], s["nu"], 0.0)  # Cboe's fill convention, h = 0 (the sidebar's banner)
except ValueError as e:  # e.g. an empty Cboe series after a failed first fetch
    model.warning(f"Validation not available: {e}")
else:
    shown = v[list(VALIDATION)].rename(columns={k: name for k, (name, _, _) in VALIDATION.items()})
    shown.insert(0, "result", np.where(v["passed"], "PASS", "FAIL"))
    with model:
        common.table(shown.rename_axis("Cboe index").reset_index().style
                     .format({name: fmt for name, fmt, _ in VALIDATION.values()}, na_rep="n/a")
                     .map(lambda r: f"color: {PASS_FAIL[r]}", subset=["result"]),
                     "Cboe index", column_config={name: st.column_config.Column(help=about)
                                                  for name, _, about in VALIDATION.values()})
    model.caption(f"Skew x{s['m']:g}, volatility x{s['nu']:g} (sidebar)")
LAUNCHED = ("Hatched: levels Cboe back-tested before the index's launch on {}. Shaded: dates before the validation window."
            "{}")
for which in ("PPUT", "PPUT3M", "CLL"):
    actual = common.pput3m() if which == "PPUT3M" else mkt[which.lower()]
    try:
        with st.spinner(f"Replicating {which}..."):
            synth = common.replica_cached(which, s["m"], s["nu"])
    except ValueError as e:
        st.caption(f"{which}: no copy ({e})")
        continue
    actual = replicate.unsplice(actual, synth, which)  # Cboe's CLL file break, neutralised as the validation does
    common.plot(charts.replication_chart(synth, actual, replicate.WINDOWS[which][0], which), key=f"replica:{which}",
                about=LAUNCHED.format(replicate.LAUNCH[which], (
                    f" Cboe's file jumps on {replicate.SPLICES[which]} with no market move behind it; the levels after that "
                    "are rescaled.") if which in replicate.SPLICES else ""))

data = common.panel("Data coverage", "First dates in this app's data, which starts in 1990. A series marked as filled is "
                    "estimated from the rest of the VIX term structure before its first date.")
first = mkt.attrs.get("first_dates", {})
coverage = pd.DataFrame({"series": list(first), "source": [SOURCES.get(k, "") for k in first],
                         "first date in the panel": list(first.values()),
                         "before it": ["filled from the VIX term structure"
                                       if mkt[k].first_valid_index() != d else "" for k, d in first.items()]})
with data:
    common.table(coverage.style.format({"first date in the panel": lambda d: "none" if pd.isna(d) else f"{d:%Y-%m-%d}"}),
                 "series")
for w in mkt.attrs.get("warnings", []):
    data.caption(f"Data note: {w}")

common.panel("Disclosures").markdown(DISCLOSURES)
