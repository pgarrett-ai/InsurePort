"""Stress lab page: one candidate under every test. Frontier (w*, the drawdown cap and the T-bill
comparisons), Bootstrap (block-bootstrap fans, the annual bootstrap), Crash odds (regime engine, Kelly,
breakeven crash frequency), Robustness (rolling windows, decades, roll offsets, selling rules) and Sensitivity
(pricing assumptions, on demand).

The bootstraps and the estimated dice read the haven off the engine's portfolio NAVs at 0 and w
(scenarios.implied_haven), not off the sleeve compounded alone: the portfolio refills the sleeve at every
rebalance (a -100% year does not empty the next), and the funding setting carries through."""

from dataclasses import astuple, replace

import numpy as np
import pandas as pd
import streamlit as st

import common
from insureport import backtest, catalog, charts, metrics, scenarios, sleeves
from insureport.catalog import CANDIDATES

FRACTION = "Type a fraction: 0.2 for 20%."
EXAMPLES = {"insurance": "crash insurance", "alpha": "steady alpha", "store_of_value": "store of value, inflation + 2%",
            "store_of_value_book": "store of value, 7% a year"}  # scenarios.BOOK_HAVENS: the page's names
RESAMPLED = {"joint": "as it happened", "reshuffle": "years reshuffled", "no_crash": "no crash years"}

p, core = common.require_portfolio("Stress lab")
s, mkt = common.settings(), common.market()
ev = common.evaluated(core)
last = st.session_state.get("evaluated") or {}  # still ranks the picker after a settings change empties ev
ranked = catalog.rank([e["row"] for e in last.values()])["candidate"].tolist() if last else []  # best first
keys = [*ranked, *(k for k in CANDIDATES if k not in last)]
common.follow("stress_candidate", ranked[0] if ranked else "universa_model")
test = common.panel("Haven under test", "A haven evaluated on Candidates keeps its parameters from there. The others run "
                    "as preset.")
key = test.selectbox("Haven", keys, key="stress_candidate", **common.KEEP, label_visibility="collapsed",
                     format_func=lambda k: CANDIDATES[k].name + (" (as evaluated)" if k in ev else " (preset)"))
if key in ev:
    args = ev[key]["args"]
else:
    c0 = replace(CANDIDATES[key], rebalance=common.rebalance_rule(CANDIDATES[key], s))
    args = common.eval_args(c0, s, common.coverage(metrics.downside_beta(core.iloc[1:], mkt["spxtr"].pct_change())))
c = common.candidate_from_tuple(args.params)
try:
    with st.spinner(f"Evaluating {c.name}..."):
        row = common.evaluate_cached(core, *args)
        _, cal = common.sleeve_cached(core, args.params, args.pricing, args.chain_path, args.cover)
except (ValueError, KeyError) as e:
    st.error(f"{c.name} cannot be evaluated: {e}")
    st.stop()
offsets = (0, *catalog.roll_offsets(c.spec)) if c.spec else ()  # roll days, business days later (0 = the base calendar)
table, nav, w_star = row["_table"], row["_nav"], row["w_star"]
held = common.held(row)  # what a rejected haven costs, as on the Overview and Candidates
w_s = held["w_eval"]  # every tab reads the haven at this one weight, as the case study does
start, end = nav.index[0], nav.index[-1]
with test:
    top = common.cards()
common.verdict_card(top, f"Growth change at {w_s:.2%}", held["d_cagr_bp"], row["verdict"], common.reason(row), (
    "Change in the portfolio's CAGR, in basis points a year. 100 bp = 1%. Held at the best weight or, when no weight helps, "
    f"at the preset's own or the smallest one tested, paid for by {common.FUNDING[args.funding]}. {common.VERDICT_HELP}"))
top.metric("Best weight", f"{w_star:.2%}", help="The weight with the highest compound growth over the sample. 0% = no tested "
           "weight helps. Picked in hindsight.")
top.metric("Drawdown change", common.signed(held["dd_change"], "+.1%"),
           help=f"Change in the portfolio's deepest fall at {w_s:.2%}. Above 0, it falls less.")
top.metric("In crashes", "n/a" if np.isnan(held["crash_change"]) else common.signed(held["crash_change"], "+.1%"),
           help=f"Mean change in the portfolio's return over the sample's crash windows, at {w_s:.2%}.")
top.metric("Sample", f"{start:%Y} to {end:%Y}", help=f"{start:%Y-%m-%d} to {end:%Y-%m-%d}, {row['years']:.1f} years with "
           f"{row['n_crashes_in_sample']} crash windows. Starts on the first date the portfolio and the haven share, "
           "inside the sidebar's dates.")
with test:
    if w_star == 1:
        st.caption(catalog.REPLACES, help="Two portfolios compared, not insurance for this one.")
    if c.model_priced:
        common.price_note(core, [args])
    common.launch_note(c, start)

# ponytail: every tab but Sensitivity computes on each run (st.tabs renders all of them; the bootstraps and the roll
# offsets are cached, so a rerun is a cache read); st.fragment or a per-tab button if a first visit gets slow
frontier_tab, boot_tab, dice_tab, robust_tab, sens_tab = st.tabs(["Frontier", "Bootstrap", "Crash odds", "Robustness",
                                                                    "Sensitivity"])

with frontier_tab:
    common.plot(charts.frontier_chart(table, args.dd_cap, row["_cash"], w_star), "Each point is a full backtest with the "
                "haven at weight w. The T-bill line sells holdings to buy T-bills at weight w. Equal weights do not cut "
                "the drawdown equally, so the like-for-like test is Beats T-bills, below.")
    twin = common.panel("Against holding T-bills instead")
    with twin:
        col = common.cards()
    at = ("the best weight within the cap" if row["w_twin"] == row["w_cap"] else
          f"{row['w_twin']:.2%}, because the best weight within the cap is " + ("n/a" if np.isnan(row["w_cap"]) else "0"))
    col.metric(f"Best within {args.dd_cap:.0%} drawdown", "n/a" if np.isnan(row["w_cap"]) else f"{row['w_cap']:.2%}",
               help="The weight with the highest growth whose max drawdown stays inside the sidebar's cap. n/a when no "
                    "weight does.")
    dd = row["d_cagr_vs_dd_matched_cash_bp"]
    col.metric("Growth vs T-bills", "n/a" if np.isnan(dd) else common.signed(dd, "+.0f") + " bp",
               help=f"CAGR a year minus that of a T-bill mix with the same max drawdown, at {at}. n/a when no T-bill mix has "
                    "that drawdown.")
    gap = row["dd_gap_vs_cagr_matched_cash"]
    col.metric("Drawdown vs T-bills", "n/a" if np.isnan(gap) else common.signed(gap, "+.1%"),
               help=f"Max drawdown minus that of a T-bill mix with the same CAGR, at {at}. Above 0, it falls less.")
    col.metric("Beats T-bills", "n/a" if np.isnan(dd) else ":green[Yes]" if row["beats_deleverage"] else ":red[No]",
               help=f"Whether it grows faster than holding less equity at the same max drawdown, at {at}.")
    if row["w_twin"] != row["w_cap"]:
        twin.caption(f"T-bill comparisons at {row['w_twin']:.2%}: no weight "
                     + ("stays within the cap" if np.isnan(row["w_cap"]) else "helps within the cap"))

with boot_tab:
    bcal = cal if len(cal) >= 2 else catalog.rebalance_calendar(nav.index, "annual")  # buy-and-hold: yearly periods
    per = backtest.period_returns(nav[[0.0, w_s]].pct_change().iloc[1:], bcal).dropna()
    ppy = max(1, round(len(per) / row["years"]))  # ponytail: mean periods a year; uneven "events" calendars blur it
    if len(per) < catalog.MIN_PERIODS:
        st.caption(f"No fan charts: {len(per)} rebalance periods, {catalog.MIN_PERIODS} needed")
    else:
        with st.spinner("Resampling 2,000 paths..."):
            boot = common.bootstrap_cached(per[0.0], scenarios.implied_haven(per[0.0], per[w_s], w_s),
                                           tuple(table.index), ppy, (5, 10, 20), args.dd_cap)
        for col, years in zip(st.columns(3), (5, 10, 20)):
            with col:
                common.plot(charts.fan_chart(boot, years), key=f"fan:{years}", about=(
                    f"2,000 paths, each built from random blocks of the sample's {len(per)} rebalance periods ({ppy} a year). "
                    f"The haven's periods are worked back from the portfolio with and without it at {w_s:.2%}, then mixed in "
                    "at every weight on the same paths. Dark band: the middle half. Light band: 5th to 95th percentile."))
    a = metrics.full_year_returns(nav[[0.0, w_s]])
    full = (f"{len(a)} full calendar years, {a.index[0]}-{a.index[-1]}" if len(a) > 1 else
            f"one full calendar year, {a.index[0]}" if len(a) else "no full calendar year")
    drawn = common.panel("25-year growth, resampled years", (
        f"25 calendar years drawn at random, 10,000 times, with the haven at {w_s:.2%}. As it happened: the portfolio "
        "and the haven keep the same year. Years reshuffled: they come from different years, so real insurance "
        "should lose its gain. "
        "No crash years: only years in which the portfolio alone lost less than 15%, the cost when no crash comes."))
    drawn.caption(f"Sample: {full}")
    haven_y = scenarios.implied_haven(a[0.0], a[w_s], w_s)
    rows = {}
    for mode in ("joint", "reshuffle", "no_crash") if len(a) else ():
        try:
            b = scenarios.book_bootstrap(a[0.0], haven_y, np.array([0.0, w_s]), mode=mode)
            rows[mode] = b.loc[round(w_s, 12), ["cagr_p5", "cagr_p50", "cagr_p95", "p_beat", "d_cagr_p50"]]
        except ValueError as e:
            drawn.caption(f"{RESAMPLED[mode]}: n/a ({e})")
    if rows:
        with drawn:
            common.table(pd.DataFrame(rows).T.rename(index=RESAMPLED).rename_axis("years drawn").reset_index().style
                         .format("{:.2%}", na_rep="n/a", subset=list(next(iter(rows.values())).index)), "years drawn", column_config={
                             "cagr_p5": st.column_config.Column("CAGR, 5th percentile", help="One path in twenty does worse."),
                             "cagr_p50": st.column_config.Column("CAGR, median"),
                             "cagr_p95": st.column_config.Column("CAGR, 95th percentile", help="One path in twenty does better."),
                             "p_beat": st.column_config.Column("Odds of beating no haven"),
                             "d_cagr_p50": st.column_config.Column("Median change in CAGR")})
        if (c.kind == "index" or c.key == "trend" or args.funding == "relever"
                or (c.spec is not None and c.spec.mode == "overlay")):
            drawn.caption("Ignore the reshuffled row here", help="This haven holds stocks itself, and mixing two different "
                          "stock years gains by itself.")

with dice_tab:
    spx_annual = scenarios.load_sp500_annual()
    reg = scenarios.regime_table(spx_annual)
    left, right = st.columns(2)
    with left:
        common.plot(charts.regime_table_fig(reg), f"Every calendar year from {spx_annual.index[0]} to {spx_annual.index[-1]}, "
                    "by the S&P 500's total return. Source: Damodaran.")
    with right:
        inputs = common.panel("Average return by kind of year", "Edit any probability or return. With the backtest chosen, the "
                              f"haven is as the portfolio held it at {w_s:.2%}, refilled at every rebalance.")
    mode = inputs.radio("Returns from", ("book", "estimated"), horizontal=True, key="dice_mode", **common.KEEP,
                        format_func=lambda m: {"book": "an example", "estimated": f"{c.name}'s backtest"}[m])
    p_crash = float(reg.at[0, "freq"])
    if mode == "book":
        inputs.caption("Example on the S&P 500, not your portfolio")
        haven = inputs.selectbox("Example", list(scenarios.BOOK_HAVENS), key="dice_haven", **common.KEEP,
                                 format_func=EXAMPLES.get)
        payoff = None
        if haven == "insurance":
            payoff = inputs.slider("Payoff in a crash year (x the premium)", 0.0, 30.0,
                                   round((1 - p_crash) / p_crash, 1), 0.5, key="dice_payoff",
                                   **common.KEEP,
                                   help="It loses 100% in every other year. The default payoff makes it break even on "
                                        "average.")
        core_j, haven_j = reg["mean_ret"].to_numpy(float), scenarios.book_haven(haven, p_crash, payoff)
        ek = f"dice:book:{haven}:{payoff}"  # a fresh table per cartoon and payoff
    else:
        try:
            _, P, n = scenarios.regime_portfolio_returns(nav[[0.0, w_s]], spx_annual)
        except ValueError:  # no full calendar year in the sample: every regime is filled by hand
            P, n = np.full((len(reg), 2), np.nan), np.zeros(len(reg), dtype=int)
        core_j, haven_j = P[:, 0], scenarios.implied_haven(P[:, 0], P[:, 1], w_s)
        inputs.caption(f"Sample: {full}", help="Years of each kind: " + ", ".join(
            f"{k}: {v}" for k, v in zip(reg["label"], n)) + ". Fill an empty row by hand. This tab sees only the "
            "average year of each kind, so its best weight can be far from the one above, which uses the actual days.")
        if args.funding == "relever":
            inputs.caption("Haven column: portfolio plus haven, less the loan's cost")
        if (haven_j < -1.005).any():
            inputs.caption("Some years read below -100%", help=common.BELOW_ALL[args.funding] + " This tab applies the figure "
                           "unchanged at every weight.")
        ek = f"dice:estimated:{hash((args, common.fingerprint(core)))}"  # hand edits belong to this backtest only
    held_in = "portfolio" if mode == "estimated" else "S&P 500"
    with inputs:
        tbl = common.kept_editor(pd.DataFrame({"regime": reg["label"], "p": reg["freq"], "core": core_j, "haven": haven_j}),
                                 "dice_table", ek, disabled=["regime"], hide_index=True, row_height=24, column_config={
                                     "regime": "S&P 500 year",
                                     "p": st.column_config.NumberColumn("probability", min_value=0.0, max_value=1.0,
                                                                        format="percent", help=FRACTION),
                                     "core": st.column_config.NumberColumn(f"{held_in} return",
                                                                           min_value=-1.0, format="percent", help=FRACTION),
                                     "haven": st.column_config.NumberColumn("haven return", min_value=-1.0,
                                                                            format="percent", help=FRACTION)})
    pj, cj, hj = (tbl[k].to_numpy(float) for k in ("p", "core", "haven"))
    if not (np.isfinite(pj).all() and abs(pj.sum() - 1) < 0.005):
        st.warning(f"Probabilities must add up to 100% (now {np.nansum(pj):.1%})")
    elif np.isnan(np.r_[cj, hj][np.r_[pj, pj] > 0]).any():
        st.warning("A kind of year has no return. Fill it in the table.")
    else:
        w = np.linspace(0, 1, 201)
        P = scenarios.book_portfolio_returns(cj, hj, w)
        k_w = scenarios.kelly_w(pj, cj, hj)
        common.plot(charts.dice_chart(w, scenarios.dice_growth(pj, P), scenarios.dice_arith(pj, P), k_w),
                    "Each year resets to (1 - w) portfolio + w haven. Arithmetic: the average year. Geometric: what one "
                    "portfolio compounds at, living through the years in turn. Only the second can be spent.")
        pi, helps = scenarios.breakeven_crash_freq(pj, cj, hj), scenarios.cost_effective(pj, cj, hj)
        above = helps == (pj[0] > pi)  # below it for a haven that does worse than the core in crashes
        with common.panel("Does it pay at these odds?"):
            col = common.cards()
        col.metric("Best weight", f"{k_w:.2%}", help="The weight with the highest geometric growth (the Kelly weight).")
        col.metric("Small position helps", ":green[Yes]" if helps else ":red[No]",
                   help="Whether growth rises with the first sliver of the haven.")
        col.metric("Break-even crash rate", "n/a" if np.isnan(pi) else f"{pi:.1%}",
                   ("" if np.isnan(pi) else f"helps {'above' if above else 'below'} it, ") + f"actual {p_crash:.1%}",
                   delta_color="off", delta_arrow="off", help=f"A small position {'raises' if helps else 'lowers'} "
                   "growth at any share of crash years." if np.isnan(pi) else "A small position raises growth when the "
                   f"share of crash years is {'above' if above else 'below'} this. A larger one needs "
                   f"{'more' if above else 'fewer'}: see the chart below.")
        top = k_w if round(k_w, 4) else 0.05 if mode == "book" else w_s  # at w* = 0, a weight that shows the haven
        sweep = scenarios.crash_frequency_sweep(pj, cj, hj, np.array(sorted({0.0, round(top / 2, 4), round(top, 4)})))
        common.plot(charts.crash_freq_chart(sweep), "The same growth if crash years came more or less often. The other "
                    "kinds of year keep their proportions.")

with robust_tab:
    for col, years in zip(st.columns(2), (5, 10)):
        with col:
            excess = backtest.rolling_excess(nav[[0.0, w_s]], years)
            if excess[w_s].notna().any():
                common.plot(charts.rolling_chart(excess, w_s, years=years), key=f"rolling:{years}", about=(
                    f"At each date, the CAGR of the {years} years before it with the haven, minus the CAGR without it. Above 0, "
                    "the haven helped."))
            else:
                st.caption(f"No rolling {years}-year chart: takes {metrics.days_per_year(nav.index) * years:,} days, sample "
                           f"has {len(nav) - 1:,}")
    left, right = st.columns(2)
    with left:
        by_decade = common.panel("By decade", "Each decade runs from the last close of the one before. One with less than a "
                                 "year in the sample is left out.")
    dec = backtest.subperiods(nav, w_s)
    names = {"cagr_0": "CAGR alone", "cagr_w": f"CAGR with {w_s:.2%}", "d_cagr": "change (bp a year)"}
    with by_decade:
        common.table(dec.set_axis([f"{y}s" for y in dec.index]).rename(columns=names).rename_axis("decade").reset_index()
                     .style.format({names["cagr_0"]: "{:.2%}", names["cagr_w"]: "{:.2%}",
                                    names["d_cagr"]: lambda x: f"{x * 1e4:+.0f}"}), "decade")
    with right:
        by_roll = common.panel("By roll day", "The same strategy with every option roll moved this many business days later. "
                               "A wide spread means the result owes a lot to timing luck.")
    d_name = f"change in CAGR at {w_s:.2%} (bp a year)"
    if len(offsets) < 2:
        by_roll.caption("No roll day to move: " + ("it buys almost every day" if c.spec else "a ready-made price series"))
    else:
        offs = {}
        with by_roll, st.spinner("Running the haven on each roll day..."):
            for k in offsets:
                sl, cl = common.sleeve_cached(core, args.params, (*args.pricing[:3], k), args.chain_path, args.cover)
                tab, _ = common.frontier_cached(core, sl, (0.0, w_s), cl, args.policy, args.funding)
                offs[k] = (tab.at[w_s, "cagr"] - tab.at[0.0, "cagr"]) * 1e4
        with by_roll:
            later = "rolled later by (business days)"
            common.table(pd.Series(offs, name=d_name).rename_axis(later).reset_index().style.format({d_name: "{:+.0f}"}), later)
    if c.spec and sleeves.sliceable(c.spec):
        by_rule = common.panel("By selling rule", (
            "The same puts under other rules for a crash. Never early: each is kept to its scheduled sale. In fifths: a fifth "
            "is sold at each of five levels, as the S&P 500 falls from that share of the way to the strike down to the strike, "
            "and the money buys the portfolio. In crashes: the average change from each crash's peak to its low, so the "
            "rebound, where a put still held gives its gain back, is left out. Calm years: the median change in the "
            f"portfolio's return in years with the S&P 500 above -15%. All at {w_s:.2%}. The best rule of this table is "
            "picked in hindsight."))
        rules = {catalog.sell_rule(x): replace(c.spec, sell_from=x, monetize_mult=None)
                 for x in sorted({*catalog.SELL_FROM, c.spec.sell_from}, key=lambda x: x or 0)}
        if c.spec.monetize_mult:
            rules[f"take profit at {c.spec.monetize_mult:g}x cost"] = c.spec
        sold, annual = {}, scenarios.load_sp500_annual()
        with by_rule, st.spinner("Running the haven under each selling rule..."):
            for rule, spec in rules.items():
                sl, cl = common.sleeve_cached(core, astuple(replace(c, spec=spec)), args.pricing, args.chain_path, args.cover)
                tab, n = common.frontier_cached(core, sl, (0.0, w_s), cl, args.policy, args.funding)
                change = tab.loc[w_s] - tab.loc[0.0]
                sold[rule + " (as set)" * (spec == c.spec)] = {
                    "growth (bp)": change["cagr"] * 1e4, "in crashes": change.filter(like="crash:").mean(),
                    "calm years": catalog.calm_years(n[w_s], n[0.0], annual).median()}
        with by_rule:
            common.table(pd.DataFrame(sold).T.rename_axis("puts sold").reset_index().style.format(
                {"growth (bp)": "{:+.0f}", "in crashes": "{:+.2%}", "calm years": "{:+.2%}"}, na_rep="n/a"), "puts sold")

with sens_tab:
    timing = "; purchases {}, {} or {} business days later".format(*offsets[1:]) if len(offsets) > 1 else ""
    if c.spec and c.spec.sell_from:
        timing += "; crash sales one or two days late"
    prices = common.panel("Other option prices", (
        "One pricing assumption at a time, the others as in the sidebar: the skew multiplier m x 0.5, 0.75, 1.25 and 1.5; "
        "the half-spread h at 0, 0.05, 0.1 and 0.2; the volatility multiplier nu at 0.8, 0.9, 1.1 and 1.2"
        f"{timing}. Each one rebuilds the hedge and its frontier."))
    sens_key = (key, args, common.fingerprint(core))  # a sweep belongs to this candidate, its arguments and sample
    m, nu, h, off = args.pricing
    variants = ([("skew", f"skew x{k:g}", (m * k, nu, h, off)) for k in (0.5, 0.75, 1.25, 1.5)]
                + [("spread", f"spread {v:g}", (m, nu, v, off)) for v in (0.0, 0.05, 0.1, 0.2)]
                + [("volatility", f"volatility x{v:g}", (m, v, h, off)) for v in (0.8, 0.9, 1.1, 1.2)]
                + [("purchase day", f"bought {v} day{'s' * (v != 1)} later", (m, nu, h, v)) for v in offsets if len(offsets) > 1]
                + [("crash sales", f"crash sales {v} day{'s' * (v != 1)} late", (m, nu, h, off, v)) for v in (1, 2)
                   if c.spec and c.spec.sell_from])
    if c.spec is None or not c.model_priced:
        prices.caption("Not model-priced: nothing to move")
    elif prices.button(f"Run {len(variants)} backtests (up to a minute)", key="run_sensitivity"):
        grid, out, dcol = tuple(table.index), [], d_name
        bar = prices.progress(0.0)
        # ponytail: serial, a sleeve + frontier rebuild each (under a minute on a 1990 start); a process pool if it drags
        for i, (name, label, pt) in enumerate(variants):
            bar.progress(i / len(variants), text=f"{label} ({i + 1} of {len(variants)})...")
            sl, cl = common.sleeve_cached(core, args.params, pt, args.chain_path, args.cover)
            tab, _ = common.frontier_cached(core, sl, grid, cl, args.policy, args.funding)
            out.append({"parameter": name, "setting": label, "best weight": backtest.best_allocation(tab, None),
                        dcol: (tab.at[w_s, "cagr"] - tab.at[0.0, "cagr"]) * 1e4})
        bar.empty()
        st.session_state.setdefault("sensitivity", {})[sens_key] = pd.DataFrame(out)
    res = st.session_state.get("sensitivity", {}).get(sens_key)
    if res is not None:
        base_d = (table.at[w_s, "cagr"] - table.at[0.0, "cagr"]) * 1e4
        for col, base, label, xfmt in ((res.columns[3], base_d, res.columns[3], None),
                                       ("best weight", w_star, "the best weight", ".2%")):
            if (res[col] == base).all():
                st.caption(f"No chart for {label}: same under every setting")
                continue
            common.plot(charts.tornado(backtest.tornado_rows(res, col, base), label, xfmt=xfmt), key=f"tornado:{col}",
                        about="For each assumption, the lowest and the highest change over its settings, named in the label "
                              "(lowest .. highest).")
        with common.panel("Every setting"):
            common.table(res.style.format({"best weight": "{:.2%}", res.columns[3]: "{:+.0f}"}, na_rep="n/a"), "setting")
