"""Diagnostics page: the loaded portfolio's crash exposure (metrics.diagnose): CAGR vs the
arithmetic mean, the volatility tax, loss-based risk, betas, crash participation, concentration and the
index-put hedge notional."""

import streamlit as st

import common
from insureport import charts, metrics, portfolio

p, core = common.require_portfolio("Diagnostics")
s, mkt = common.settings(), common.market()
spx_r = mkt["spxtr"].pct_change()
with st.spinner("Diagnosing the portfolio..."):
    d = metrics.diagnose(core, spx_r, p, mkt)

nav = metrics.nav_from_returns(core.loc[d["start"] : d["end"]])
years = metrics.full_year_returns(nav)  # diagnose's mean and tax are over these full calendar years
c = common.cards("small")  # fixed-width cards: three fit across a 1024 px window
CARD = 165  # px: one width for every card, so the wrapped rows line up
c.metric("CAGR", f"{d['cagr']:.2%}", width=CARD, help=f"Compound growth a year. The S&P 500's: {d['spx_cagr']:.2%}.",
         **common.delta((d["cagr"] - d["spx_cagr"]) * 1e4, "bp vs S&P 500"))
c.metric("Max drawdown", f"{d['max_dd']:.1%}", width=CARD,
         help=f"The deepest fall from a peak. The S&P 500's: {d['spx_max_dd']:.1%}.",
         **common.delta((d["max_dd"] - d["spx_max_dd"]) * 100, "pts vs S&P 500", 1))
c.metric("Arithmetic mean", "n/a" if years.empty else f"{d['arith']:.2%}", width=CARD,
         help="Mean full-calendar-year return: what an average year pays, not what the portfolio compounds.")
c.metric("Volatility tax", "n/a" if years.empty else f"{d['vol_tax']:.2%}", width=CARD, help=(
    "What swings in value cost: the arithmetic mean minus the compound (geometric) mean." if years.empty else
    f"What swings in value cost: the arithmetic mean minus the compound (geometric) mean, over the {len(years)} full "
    f"calendar years {years.index[0]} to {years.index[-1]}. Half the variance, a common shortcut, gives "
    f"{d['vol_tax_approx']:.2%}. The CAGR card covers every day of the sample, so it can differ a little."))
c.metric("Time under water", f"{d['tuw']:.0%}", help="Share of days below the running peak.", width=CARD)
c.metric("Longest recovery", f"{d['longest_recovery_days']:,} days", width=CARD,
         help="The most calendar days from a peak until the portfolio was back at it.")
c.metric("Beta", f"{d['beta']:.2f}", width=CARD, help="How far the portfolio moves when the S&P 500 moves 1%.")
c.metric("Downside beta", f"{d['downside_beta']:.2f}", help="Beta on the S&P 500's down days only.", width=CARD)
if years.empty:
    st.caption("No full calendar year in the sample")

navs = {"Portfolio": nav}
if set(p.weights) != {"^SP500TR"}:  # the index itself would cover its own line
    navs["S&P 500 TR"] = metrics.nav_from_returns(spx_r.loc[d["start"] : d["end"]])
if s["leverage"]:  # the "hold more equity" comparison: the core levered at rf + 50 bp
    for L in (1.25, 1.5):
        try:
            levered = portfolio.lever(core.loc[d["start"] :], mkt["rf"], L)
            navs[f"Portfolio levered {L}x"] = metrics.nav_from_returns(levered)
        except ValueError as e:
            st.caption(f"{L}x not shown: {e}")
left, right = st.columns(2, gap="large")
with left:
    common.plot(charts.growth_chart(navs))
with right:
    common.plot(charts.underwater_chart(nav))
if not years.empty:
    common.plot(charts.annual_bars(years, d["arith"], d["arith"] - d["vol_tax"]),
                f"Full calendar years only. Arithmetic mean {d['arith']:.1%}, compound {d['arith'] - d['vol_tax']:.1%}. The "
                "gap is the volatility tax: a portfolio lives off the lower line.")

crashes = d["crashes"]
if crashes.empty:
    st.subheader("Crash returns vs the S&P 500")
    st.info("No complete crash window between these dates")
else:
    common.plot(charts.crash_table_fig(crashes), "Each window runs from the S&P 500's peak to its low. Participation is the "
                "portfolio's return divided by the index's: 100% means it fell just as far.")
    shown = crashes.assign(participation=crashes["ret"] / crashes["bench_ret"])
    st.dataframe(shown.style.format({"start": "{:%Y-%m-%d}", "end": "{:%Y-%m-%d}", "ret": "{:.1%}",
                                     "bench_ret": "{:.1%}", "participation": "{:.0%}"}),
                 column_config={"ret": "portfolio", "bench_ret": "S&P 500 TR"})

concentration, hedging = st.columns(2, gap="large")
concentration.subheader("Concentration", help="Of the holdings other than cash. An index or a fund counts as one holding. "
                        "Index puts hedge the market's part of the risk, not a single company's.")
if set(p.weights) == {"CASH"}:
    concentration.caption("All cash")
else:
    with concentration:
        c = common.cards()
    c.metric("HHI", f"{d['hhi']:.3f}", help="Herfindahl-Hirschman index: the sum of the squared weights. 1 = one holding.")
    c.metric("Effective N", f"{d['eff_n']:.1f}", help="1 / HHI: how many equal holdings would be as concentrated.")
    c.metric("Top holding", f"{d['top1']:.0%}")
    c.metric("Top 5", f"{d['top5']:.0%}")

hedge = d["hedge"]
floored = " A negative downside beta needs no index puts." if d["downside_beta"] < 0 else ""
hedging.subheader(f"Index puts for \\${p.value:,.0f}", help=(
    f"Notional = value x downside beta = \\${p.value:,.0f} x {max(d['downside_beta'], 0.0):.2f}.{floored} One SPX contract "
    f"covers 100 x the index ({mkt['spx'].dropna().iloc[-1]:,.0f}), one XSP contract a tenth of that. Round to whole "
    "contracts."))
with hedging:
    c = common.cards()
c.metric("Hedge notional", f"${hedge['notional']:,.0f}")
c.metric("SPX contracts", f"{hedge['spx_contracts']:.2f}")
c.metric("XSP contracts", f"{hedge['xsp_contracts']:.1f}")
