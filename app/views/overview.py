"""Overview page: the case study's answer, for someone seeing InsurePort for the first time. What every haven did to an
S&P 500 portfolio's growth, what the Universa-style hedge cost and bought, how often crashes would have to come for it
to pay, and how far to trust that.

Reads figures/case_study_tables.md and the packaged S&P 500 years only: no market data, so it opens at once and
offline. tests/test_app.py holds the sentences written out here to those tables."""

import numpy as np
import pandas as pd
import streamlit as st

import common
from insureport import catalog, charts, scenarios

HEDGE = "universa_model"

points = common.case_table("t03c_ce_plane").query("core == 'spx'").set_index("candidate")
core = common.case_table("t01_cores").set_index("core").loc["spx"]
first, last = pd.Timestamp(core["start"]), pd.Timestamp(core["end"])

st.title("Does crash insurance make a portfolio grow faster?")
st.markdown(f"""
**Not reliably.** From {first.year} to {last.year}, ten of the eleven havens built from index puts left an S&P 500
portfolio growing more slowly than the index alone, at every size tested. The other one, the prototype from Spitznagel's
*The Dao of Capital*, added less than a tenth of a point a year with a tenth of a percent of the portfolio, and lost
even that without the 2020 crash or with its puts rolled a week later.

Gold added about a third of a point a year and trend following about a quarter, at best weights picked in hindsight.
Gold then failed three of its five robustness checks, and trend following lost a little in the median 25-year resample.

The test is Mark Spitznagel's, from *Safe Haven* (2021): a hedge is worth holding only if the whole portfolio compounds
faster with it. Cutting losses is not enough.
""")

havens = pd.DataFrame([{"name": c.name + ("*" if points.at[k, "verdict"] == "insufficient history" else ""),
                        "w_eval": common.pct(points.at[k, "w_eval"]), "d_cagr_bp": points.at[k, "d_cagr_bp"],
                        "verdict": points.at[k, "verdict"], "put_based": k in catalog.PUT_BASED}
                       for k, c in catalog.CANDIDATES.items() if c.archetype != "baseline"])
st.plotly_chart(charts.haven_bars(havens), key="havens")
st.caption("Each haven at its best weight or, when the best weight is none, at the preset's own or the smallest one "
           "tested, over the dates it has. * Under 10 years of history.")
with st.expander("The numbers behind this chart"):
    st.dataframe(havens.sort_values("d_cagr_bp", ascending=False), hide_index=True, column_config={
        "name": "haven", "w_eval": st.column_config.NumberColumn("share of the portfolio", format="percent"),
        "d_cagr_bp": st.column_config.NumberColumn("change in growth (bp a year)", format="%+d"),
        "put_based": "built from index puts"})

st.header("What the Universa-style hedge cost, and what it bought")
w, cost = points.at[HEDGE, "w_eval"], points.at[HEDGE, "d_cagr_bp"] / 1e4
st.markdown(f"Universa's model portfolio keeps {w} in far out-of-the-money S&P 500 puts and the rest in the index. "
            "Rebuilt here with model prices, it softened the sudden crashes and cost growth in every other kind of year.")
crises = common.case_table("t10_scenarios").set_index("window")
alone, hedged = crises["S&P 500 TR (unhedged)"], crises[f"{HEDGE} at {w}"]
growth = common.pct(core["cagr"])
st.table(pd.DataFrame(
    [("Growth a year", f"{growth:.1%}", f"{growth + cost:.1%}"),
     *((label, f"{common.pct(alone[k]):.1%}", f"{common.pct(hedged[k]):.1%}")
       for label, k in (("2008", "2008"), ("First quarter of 2020", "Q1 2020"), ("2022, a slow decline", "2022")))],
    columns=["", "S&P 500 alone", "With the hedge"]).set_index(""))

st.header("How often would crashes have to come?")
spx = scenarios.load_sp500_annual()
reg = scenarios.regime_table(spx)
freq, crash = reg["freq"].to_numpy(), float(reg.at[0, "freq"])
dice_table = common.case_table("t07c_dice")
dice = dice_table.query("core == 'spx'").set_index("candidate").loc[HEDGE]
sample = spx.loc[first.year + 1 : last.year - 1]  # the full calendar years behind the hedge's returns
kind = scenarios.regime_of(sample.to_numpy())
grid = np.linspace(0, 0.4, 81)
gain = {}
for name, core_j, haven_j, share in (
        ("Textbook insurance, 3%", reg["mean_ret"], scenarios.book_haven("insurance", crash), 0.03),
        (f"Universa-style puts, {w}", sample.groupby(kind).mean(),
         np.array([common.pct(dice[f"haven {label}"]) for label in reg["label"]]), common.pct(w))):
    sweep = scenarios.crash_frequency_sweep(freq, np.asarray(core_j), haven_j, np.array([0, share]), grid=grid)
    gain[name] = (sweep.iloc[:, 1] - sweep.iloc[:, 0]) * 1e4
gain = pd.DataFrame(gain)
st.markdown(f"A crash year is one where the S&P 500 loses 15% or more: {reg.at[0, 'count']} of the "
            f"{reg['count'].sum()} years from {spx.index[0]} to {spx.index[-1]}. Move the slider to see what each hedge "
            "would do if they came more or less often.")
pick = st.slider("Crash years, as a share of all years", 0, 40, round(crash * 100), format="%d%%", key="crash_share",
                 **common.KEEP)
now = crash if pick == round(crash * 100) else pick / 100  # the untouched slider means the actual share, unrounded
st.markdown(f"If {now:.0%} of years were crash years, " + " and ".join(
    f"**{name.split(',')[0].lower().replace('universa', 'Universa')}** would change growth by "
    f"**{np.interp(now, grid, gain[name]) / 100:+.1f} points a year**" for name in gain) + ".")
st.plotly_chart(charts.crash_breakeven_chart(gain, crash, now), key="breakeven")
st.caption(f"Textbook insurance is the book's cartoon: it gains {scenarios.book_haven('insurance', crash)[0]:,.0%} in a "
           "crash year and loses everything in any other. The puts earn their average return in each kind of year from "
           f"{sample.index[0]} to {sample.index[-1]}, which holds only {np.bincount(kind)[0]} crash years. Years "
           "without a crash keep their historical mix. The break-even shares are for these position sizes; for a very "
           f"small position they are {dice_table.set_index('candidate').at['insurance cartoon', 'breakeven_pi']} and "
           f"{dice['breakeven_pi']}, the figures the case study quotes.")

st.header("How far to trust this")
check = common.case_table("t09_validation").set_index("target")
rolls = common.case_table("t06c_roll_offsets").query("core == 'spx'").set_index("candidate").loc[HEDGE]
later = "{:+.1f}, {:+.1f} and {:+.1f}".format(*(rolls[f"d_cagr_off{k}_bp"] / 100 for k in (5, 10, 15)))
gaps = sorted(-common.pct(check.at[k, "dcagr"]) * 100 for k in ("PPUT", "PPUT3M"))
st.markdown(f"""
- **Option prices are modelled, not traded quotes, and the model fails its own check.** Its copies of two Cboe put
  indices move with the real ones (correlation {check.at["PPUT", "corr"]:.2f}) but trail them by {gaps[0]:.1f} and
  {gaps[1]:.1f} points a year, so it overcharges for puts near the market price. No free index checks the far
  out-of-the-money ones.
- **The day the puts are rolled matters too.** Rolled 5, 10 or 15 business days later, the Universa-style hedge
  changes growth by {later} points a year instead of {rolls["d_cagr_off0_bp"] / 100:+.1f}.
- **Cboe's put and collar indices need no model, and they slowed the portfolio too**: two that buy puts (PPUT, PPUT3M)
  and one that also sells calls (CLL).
- **Crashes are rare.** One more, or one fewer, would move these numbers.
""")

st.header("Test it on a portfolio")
st.markdown("The live pages run the same tests on today's data. They open on the S&P 500; load your own holdings on the "
            "Portfolio page.")
for path, label, icon in (("portfolio", "Choose a portfolio", "account_balance_wallet"),
                          ("diagnostics", "See how it behaves in a crash", "monitor_heart"),
                          ("candidates", "Rank safe havens for it", "shield"),
                          ("stress_lab", "Stress-test one haven", "science")):
    st.page_link(f"views/{path}.py", label=label, icon=f":material/{icon}:")
st.caption(f"Figures from the case study, data to {last:%Y-%m-%d}. Research, not investment advice. Not affiliated with "
           "Universa Investments, Cboe or Cambria.")
