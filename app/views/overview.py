"""Overview page: the case study's answer on one screen. Verdict cards, every haven's change in growth, when to sell the
Universa-style puts in a crash and what they did in past ones, how solid the numbers are, and how often crashes would
have to come.

Reads figures/case_study_tables.md and the packaged S&P 500 years only: no market data, so it opens at once and
offline. tests/test_app.py holds the words written out here to those tables."""

import numpy as np
import pandas as pd
import streamlit as st

import common
from insureport import catalog, charts, scenarios

HEDGE = "universa_model"
CARDS = {  # candidate: (label, detail)
    HEDGE: ("Universa-style puts", "Far out-of-the-money S&P 500 puts at model prices, bought every week and sold in parts "
            "as a crash deepens. Universa's live rules are not public."),
    "dao_ch9": ("Deep OTM puts",
                "Half a percent of the portfolio a month on puts very far out of the money. The 2020 crash paid them well. "
                "In each of the three decades before, growth fell."),
    "gold": ("Gold", "Measured from 2004. It fails on 10-year windows, since 2015 and without its best crash year."),
    "trend": ("Trend following", "Leaves stocks when their 12-month trend turns down. In the median resampled 25 years it "
              "loses a little growth.")}

points = common.case_table("t03c_ce_plane").query("core == 'spx'").set_index("candidate")
tested = common.case_table("t03_frontiers").query("core == 'spx'").set_index("candidate")
core = common.case_table("t01_cores").set_index("core").loc["spx"]
first, last = pd.Timestamp(core["start"]), pd.Timestamp(core["end"])
growth = common.pct(core["cagr"])
havens = pd.DataFrame([{"name": c.name + ("*" if points.at[k, "verdict"] == "insufficient history" else ""),
                        "w_eval": common.pct(points.at[k, "w_eval"]), "d_cagr_bp": points.at[k, "d_cagr_bp"],
                        "verdict": common.VERDICT[points.at[k, "verdict"]], "put_based": k in catalog.PUT_BASED}
                       for k, c in catalog.CANDIDATES.items() if c.archetype != "baseline"])
puts = havens[havens["put_based"]]

strip = common.page_strip(f"{(puts['d_cagr_bp'] < 0).sum()} of {len(puts)} put hedges cut growth", (
    "Eleven hedges built from S&P 500 index puts, each added to an S&P 500 portfolio. A hedge passes only if the whole "
    "portfolio compounds faster with it. Smaller losses alone are not enough."))
common.quote_line(strip, "S&P 500 TR 100%", {"CAGR": f"{growth:+.2%}", "Max drawdown": core["max_dd"],
                                             "Sample": f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"},
                  "The portfolio every hedge on this page was added to. The other pages load your own.")
with common.panel("Growth change a year, four hedges", common.VERDICT_HELP):
    row = common.cards()
for k, (label, about) in CARDS.items():
    best, size, spec = common.pct(tested.at[k, "w_star"]), common.pct(points.at[k, "w_eval"]), catalog.CANDIDATES[k].spec
    common.verdict_card(
        row, f"{label}, {size * 100:.3g}%{' in hindsight' * (best > 0)}",
        points.at[k, "d_cagr_bp"], points.at[k, "verdict"], common.reason(tested.loc[k].to_dict() | {"w_star": best}),
        f"{about}{' The weight is the best one over this same history.' * (best > 0)} Change in compound growth, basis "
        f"points a year. 100 bp = 1%.{' Spends: the share of the portfolio paid for puts, before any payoff.' * bool(spec)}",
        f"spends **{12 * spec.premium_frac * size * 100:.3g}%** a year" if spec else None)  # both put presets buy every month

w, cost = points.at[HEDGE, "w_eval"], points.at[HEDGE, "d_cagr_bp"] / 1e4
bars, side = st.columns([3, 2])
with bars:
    common.plot(charts.haven_bars(havens), key="havens", about=(
        "Each haven at its best weight or, when no weight helps, at the preset's own or the smallest one tested. Each is "
        "measured over the dates it has: gold, for one, from 2004. * Under 10 years of history."))
    with st.expander("Numbers"):
        common.table(havens.sort_values("d_cagr_bp", ascending=False).style.format(
            {"w_eval": lambda x: f"{x * 100:.3g}%", "d_cagr_bp": "{:+.0f}"}), "name", column_config={
            "name": "haven", "w_eval": "weight", "d_cagr_bp": "growth change (bp a year)",
            "verdict": st.column_config.Column("verdict", help=common.VERDICT_HELP), "put_based": "index puts"})
    sell = common.panel("When to sell the puts", (
        "A put is worth most near a crash's low and loses it in the rebound. The preset sells each put in fifths, from "
        "half-way between the purchase-day index and the strike down to the strike, and buys the S&P 500 with the money. "
        "Designed on US crashes, the rule was then run unchanged on 19 other stock indices: it beat never selling early in "
        "all 19. Growth: the change over the S&P 500, basis points a year. A day late: every crash sale one trading day "
        "after its signal."))
    rules = common.case_table("t08b_selling_rules").set_index("rule")
    rules = rules.loc[[catalog.sell_rule(x) for x in (None, catalog.UNIVERSA_SPEC.sell_from, 1.0)]]
    sell.table(pd.DataFrame(
        {name: [common.signed(v, "+.0f") for v in rules[k]]
         for name, k in (("Growth (bp)", "d_cagr_bp"), ("a day late (bp)", "d_cagr_day_late_bp"))}
        | {k: [common.signed(common.pct(v), "+.1%") for v in rules[k]] for k in ("2008", "Q1 2020")},
        index=[rule.capitalize() for rule in rules.index]))

spx = scenarios.load_sp500_annual()
sample = spx.loc[first.year + 1 : last.year - 1]  # the full calendar years behind the hedge's returns
kind = scenarios.regime_of(sample.to_numpy())
with side:
    past = common.panel("Universa-style puts", (
        f"{w} of the portfolio in a put fund: mostly T-bills, with "
        f"{catalog.UNIVERSA_SPEC.premium_frac * common.pct(w):.2%} of the portfolio spent on puts each month. The rest is in "
        "the S&P 500. The puts soften a sudden crash and cost growth in every other kind of year."))
    crises = common.case_table("t10_scenarios").set_index("window")
    alone, hedged = crises["S&P 500 TR (unhedged)"], crises[f"{HEDGE} at {w}"]
    past.table(pd.DataFrame(
        [(label, f"{index:+.1%}", common.signed(puts_too, "+.1%", than=index)) for label, index, puts_too in (
            ("Growth a year", growth, growth + cost),
            *((k, common.pct(alone[k]), common.pct(hedged[k])) for k in ("2008", "Q1 2020", "2022")))],
        columns=["", "S&P 500", "With puts"]).set_index(""))
    check = common.case_table("t09_validation").set_index("target")
    rolls = common.case_table("t06c_roll_offsets").query("core == 'spx'").set_index("candidate").loc[HEDGE]
    moved = [int(rolls[f"d_cagr_off{k}_bp"]) for k in range(4)]
    own = points.loc[["pput_idx", "pput3m_idx", "cll_idx"], "d_cagr_bp"]
    gaps, good = check["dcagr"].map(common.pct) * 100, check["passed"] == "yes"
    with common.panel("How solid is this?"):
        c = common.cards()
    c.metric("Option model", common.passes(good), help=(
        "Its copies of Cboe's PPUT and PPUT3M stay within limits set beforehand. Its copy of the collar, CLL, strays too far "
        f"from month to month. Growth against the real indices: {gaps['PPUT']:+.1f}, {gaps['PPUT3M']:+.1f} and "
        f"{gaps['CLL']:+.1f} points a year."))
    c.metric("Far OTM put prices", ":yellow[3% low]", help=(
        "Against a second source's quotes of S&P 500 ETF puts 25-35% out of the money, 2010-2023, the model is 3% too cheap in "
        "the median: from 20% too cheap in 2018 to 17% too dear in 2013."))
    c.metric("Roll-day luck", f"{min(moved):+d} to {max(moved):+d} bp", help=(
        f"The Universa-style puts traded {rolls['days'].replace('/', ', ')} business days later change growth by "
        f"{moved[0]:+d}, {moved[1]:+d}, {moved[2]:+d} or {moved[3]:+d} bp a year."))
    c.metric("Cboe's own indices", f"{own.min():+.0f} to {own.max():+.0f} bp", help=(
        "Cboe's put and collar indices (PPUT, PPUT3M, CLL) at 5%. They need no price model, and growth still fell."))
    c.metric("Crash years", f"{np.bincount(kind)[0]} of {len(sample)}", help=(
        "Years in the sample with the S&P 500 down 15% or more. So few that one more, or one fewer, could change the "
        "growth results."))

reg = scenarios.regime_table(spx)
freq, crash = reg["freq"].to_numpy(), float(reg.at[0, "freq"])
dice_table = common.case_table("t07c_dice")
dice = dice_table.query("core == 'spx'").set_index("candidate").loc[HEDGE]
grid = np.linspace(0, 0.4, 81)
gain = {}
for name, core_j, haven_j, share in (
        ("Ideal insurance, 3%", reg["mean_ret"], scenarios.book_haven("insurance", crash), 0.03),
        (f"Universa-style puts, {w}", sample.groupby(kind).mean(),
         np.array([common.pct(dice[f"haven {label}"]) for label in reg["label"]]), common.pct(w))):
    sweep = scenarios.crash_frequency_sweep(freq, np.asarray(core_j), haven_j, np.array([0, share]), grid=grid)
    gain[name] = (sweep.iloc[:, 1] - sweep.iloc[:, 0]) * 1e4
gain = pd.DataFrame(gain)
with side:
    more = common.panel("What if crashes came more often?", (
        f"A crash year is one with the S&P 500 down 15% or more: {reg.at[0, 'count']} of the {reg['count'].sum()} years from "
        f"{spx.index[0]} to {spx.index[-1]}."))
    pick = more.slider("Crash years, share of all years", 0, 40, round(crash * 100), format="%d%%", key="crash_share",
                       **common.KEEP)
    now = crash if pick == round(crash * 100) else pick / 100  # the untouched slider means the actual share, unrounded
    with more:
        c = common.cards()
    for name in gain:
        c.metric(name, common.signed(np.interp(now, grid, gain[name]), "+.0f") + " bp",
                 help=f"Change in growth a year if {now:.0%} of years were crash years.")
    common.plot(charts.crash_breakeven_chart(gain, crash, now, spx.index[0]), key="breakeven", about=(
        f"Ideal insurance is a thought experiment: it gains {scenarios.book_haven('insurance', crash)[0]:,.0%} in a crash "
        "year and loses everything in any other, so on its own its average return is zero. The puts earn their average "
        f"return in each kind of year from {sample.index[0]} to {sample.index[-1]}. Years without a crash keep "
        "their historical mix. The break-even shares are for these position sizes; for a very small position they are "
        f"{dice_table.set_index('candidate').at['insurance cartoon', 'breakeven_pi']} and {dice['breakeven_pi']}."))

st.page_link("views/portfolio.py", label="Test your own portfolio")
st.caption("Research, not investment advice", help=f"Case study data to {last:%Y-%m-%d}. Not affiliated with Universa "
           "Investments, Cboe or Cambria.")
