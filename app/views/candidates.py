"""Candidates page: the shortlist for this portfolio (catalog.suggest), per-candidate parameters, and
Evaluate -> one table of verdicts at the weight each haven is read at. Behind it, in tabs: the bars, the
cost-effectiveness plane, payoff scatters, every measure (catalog.rank) on the portfolio and on the haven alone, the three
denominators of option sleeves, the notes and the Universa known-answer table."""

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

import common
from insureport import catalog, charts, data, metrics, scenarios, sleeves
from insureport.backtest import Policy
from insureport.catalog import CANDIDATES, REBALANCE, Candidate

PCT = ["w_star", "w_cap", "cagr_unhedged", "cagr_star", "maxdd_unhedged", "maxdd_star", "p_beat_10y", "rolling10_win_rate",
       "calm_year_bleed", "crash_payoff_mean", "critic_sleeve_cagr", "critic_alpha", "dd_gap_vs_cagr_matched_cash",
       "avg_premium_yr", "weight held", "crash_change", "sleeve CAGR (on sleeve capital)", "net return on premium"]
BP = ["d_cagr_bp", "held_bp", "d_cagr_p50_bp", "d_cagr_vs_dd_matched_cash_bp", "portfolio dCAGR (bp/yr)"]
SUMMARY = ["candidate", "verdict", "why", "weight held", "held_bp", "dd_change", "crash_change", "sample_start"]
PORTFOLIO_VIEW = ["candidate", "verdict", "sample_start", "w_star", "cagr_unhedged", "cagr_star", "d_cagr_bp",
                  "maxdd_unhedged", "maxdd_star", "p_beat_10y", "d_cagr_p50_bp", "rolling10_win_rate", "w_cap",
                  "d_cagr_vs_dd_matched_cash_bp", "beats_deleverage", "dd_gap_vs_cagr_matched_cash", "calm_year_bleed",
                  "crash_payoff_mean", "avg_premium_yr", "robustness"]
OWN_VIEW = ["candidate", "verdict", "sample_start", "critic_sleeve_cagr", "critic_sleeve_sharpe", "critic_alpha",
            "critic_beta"]
CHECKS = {"rolling10": "10-year windows", "since2015": "since 2015", "ex_best_crash_year": "without its best crash year",
          "crash_edge_-10%": "crash from -10%", "crash_edge_-20%": "crash from -20%", "roll_offsets": "other roll days",
          "sold_day_late": "crash sales a day late", "mid_fills": "no spread",
          "far_puts_dearer": "dearer far puts"}  # evaluate's checks: the page's names
AT_ZERO = " When the best weight is 0, read at the smallest weight tested."
AT_CAP = (" Read at the best weight within the drawdown cap or, when that is n/a or 0, at the weight in the verdict table.")
COLUMNS = {  # engine name (the frames keep it): (header, info)
    "candidate": ("Haven", None),
    "verdict": ("Verdict", common.VERDICT_HELP),
    "held_bp": ("Growth change (bp)", "Change in the portfolio's CAGR at that weight, in basis points a year. 100 bp = 1%."),
    "dd_change": ("Max DD change", "Change in the portfolio's deepest fall at that weight. Above 0, it falls less."),
    "crash_change": ("In crashes", "Mean change in the portfolio's return over the sample's crash windows at that weight."),
    "why": ("Why", "What decided the verdict. The All measures tab names each robustness check."),
    "sample_start": ("From", "The first date the portfolio and the haven share, inside the sidebar's dates."),
    "w_star": ("Best weight", "The share of the portfolio with the highest compound growth over the sample. "
               "Picked in hindsight."),
    "cagr_unhedged": ("CAGR alone", "Compound growth a year without the haven."),
    "cagr_star": ("CAGR with it", "Compound growth a year at the best weight."),
    "d_cagr_bp": ("Change (bp)", "Change in CAGR at the best weight, in basis points a year."),
    "maxdd_unhedged": ("Max DD alone", "The deepest fall from a peak without the haven."),
    "maxdd_star": ("Max DD with it", "The deepest fall from a peak at the best weight."),
    "p_beat_10y": ("10-yr odds", "The share of resampled 10-year paths on which the portfolio grows faster with the "
                   "haven. Blocks of history are drawn at random, 2,000 times."),
    "d_cagr_p50_bp": ("Median 25-yr (bp)", "The median change in CAGR over 25-year paths built from calendar years "
                      "drawn at random."),
    "rolling10_win_rate": ("10-yr windows won", "The share of all 10-year windows in the sample in which the "
                           "portfolio grew faster with the haven."),
    "w_cap": ("Best within cap", "The weight with the highest growth whose max drawdown stays inside the sidebar's "
              "cap. n/a when no weight does."),
    "d_cagr_vs_dd_matched_cash_bp": ("vs T-bills (bp)", "CAGR minus that of a mix of the portfolio and T-bills with "
                                     "the same max drawdown." + AT_CAP),
    "beats_deleverage": ("Beats T-bills", "Whether the haven grows faster than holding less equity at the same max "
                         "drawdown. n/a when no T-bill mix has that drawdown." + AT_CAP),
    "calm_year_bleed": ("Calm-year change", "The mean change in the portfolio's return in years with the S&P 500 "
                        "above -15%. 2020 is one of them and can turn this mean by itself. For option hedges the "
                        "Notes tab adds a median, at the weight it names." + AT_ZERO),
    "crash_payoff_mean": ("Crash change", "The mean change in the portfolio's return over the sample's crash "
                          "windows." + AT_ZERO),
    "robustness": ("Robustness checks", "Run only for a haven that passes. It must win half the 10-year windows, and still "
                   "raise growth since 2015, without its best crash year, with crashes counted from -10% or -20%, and, for "
                   "options, on other roll days, at other prices and with its crash sales a day late."),
    "critic_sleeve_cagr": ("CAGR", "Compound growth a year of the haven alone, never refilled: one wipe-out reads "
                           "-100%."),
    "critic_sleeve_sharpe": ("Sharpe", "Return above T-bills per unit of volatility."),
    "critic_alpha": ("Alpha", "Return a year not explained by the S&P 500: the mean daily alpha x 252."),
    "critic_beta": ("Beta", "How far the haven moves when the S&P 500 moves 1%."),
    "dd_gap_vs_cagr_matched_cash": ("Drawdown saved", "Max drawdown against that of a T-bill mix with the same CAGR. "
                                    "Above 0, the haven's portfolio falls less." + AT_CAP),
    "avg_premium_yr": ("Premium a year", "Spent on options, as a share of the portfolio." + AT_ZERO),
    "weight held": ("Weight", "The best weight or, when no weight helps, the preset's own or the smallest one tested."),
    "portfolio dCAGR (bp/yr)": ("On the portfolio (bp)", "Change in the portfolio's CAGR at that weight."),
    "sleeve CAGR (on sleeve capital)": ("On the money set aside", "Compound growth a year of the haven alone, never "
                                        "refilled: one wipe-out reads -100%."),
    "net return on premium": ("On the premium", "Option profit per dollar of premium, T-bill interest taken off. "
                              "-100% means every premium dollar was lost. n/a when the hedge also holds the portfolio "
                              "or Treasuries, or is refilled while it holds options, as a rebalance band makes it do."),
}


def plain(text: str) -> str:
    """The engine's names for the robustness checks, in words."""
    for name, words in CHECKS.items():
        text = text.replace(name, words)
    return text


def columns(names: list[str]) -> dict:
    """st.dataframe's column_config: each column's header and, in its info box, how it is worked out."""
    return {k: st.column_config.Column(COLUMNS[k][0], help=COLUMNS[k][1]) for k in names if k in COLUMNS}


def styled(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    """Percent / bp formats, n/a for NaN, the verdict in the pages' word and its status colour, changes in green and red."""
    fmt = {c: "{:.2%}" for c in PCT if c in df} | {c: "{:+.0f}" for c in BP if c in df}
    fmt |= {c: "{:.2f}" for c in ("critic_sleeve_sharpe", "critic_beta") if c in df}
    fmt |= {c: "{:+.1%}" for c in ("dd_change", "crash_change") if c in df}
    fmt |= {c: f for c, f in (("sample_start", "{:%Y-%m-%d}"), ("verdict", common.VERDICT.get)) if c in df}
    out = df.style.format(fmt, na_rep="n/a")
    if "verdict" in df:
        out = out.map(lambda v: f"color: {charts.STATUS.get(v, charts.NEUTRAL)}", subset=["verdict"])
    if signs := [c for c in ("held_bp", "dd_change", "crash_change") if c in df]:
        out = out.map(lambda x: f"color: {charts.UP if x > 0 else charts.NEG if x < 0 else charts.NEUTRAL}", subset=signs)
    return out


def edit(c: Candidate, s: dict, beta_down: float) -> tuple[Candidate, float]:
    """The candidate as edited in its tab (legs' OTM / tenor / hold, premium a month, purchases a month, the two selling
    rules, rebalance; the sidebar's rebalance overrides) and the overlay coverage (downside beta by default)."""
    cover = common.coverage(beta_down)
    st.caption(c.note)
    if s["rebalance"] == "preset":
        rules = [r for r in REBALANCE if c.spec or r != "events"]  # events = option roll days
        reb = st.selectbox("Rebalance", rules, index=rules.index(c.rebalance), key=f"{c.key}:rebalance", **common.KEEP,
                           format_func=lambda r: common.RULES.get(r, r))
    else:
        reb = common.rebalance_rule(c, s)
        st.caption(f"Rebalance: {common.RULES.get(reb, reb)}" + (" (sidebar)" if reb == s["rebalance"] else
                                                                 ", its own: no roll days to follow"))
    if c.spec is None:
        return replace(c, rebalance=reb), cover
    legs = []
    for i, L in enumerate(c.spec.legs):
        col = st.columns(3)
        what = f"Leg {i + 1}: {'long' if L.qty > 0 else 'short'} {'put' if L.cp == 'P' else 'call'}"
        if L.otm is None:
            col[0].caption(f"{what}, strike at delta {abs(L.delta):g}")
            otm = None
        else:
            otm = col[0].number_input(f"{what}, OTM (%)", 0.0, 90.0, L.otm * 100, 1.0, key=f"{c.key}:otm{i}",
                                      **common.KEEP) / 100
        tenor = col[1].number_input("Tenor (months)", 1, 24, L.tenor_months, key=f"{c.key}:tenor{i}", **common.KEEP)
        hold = col[2].number_input("Hold (months)", 1, 24, L.hold_months or L.tenor_months, key=f"{c.key}:hold{i}",
                                   **common.KEEP)
        # an overlay buys a leg again when it closes: opening faster would stack the hedge, slower would leave gaps
        every = int(hold) if c.spec.mode == "overlay" else L.every_months
        legs.append(replace(L, otm=otm, tenor_months=int(tenor), hold_months=int(hold), every_months=every))
    spec, col = replace(c.spec, legs=tuple(legs)), st.columns(2)
    if spec.mode == "premium":
        # the composite and an "events" calendar have no reset between rolls: the budget follows the haven's current value
        at_reset = spec.budget_base == "anchor" and c.kind != "composite" and reb != "events"
        frac = col[0].number_input("Premium a month (% of the haven)", 0.1, 100.0, spec.premium_frac * 100,
                                   key=f"{c.key}:premium", **common.KEEP,
                                   help="Spent on new options every month, as a share of the money in the haven"
                                        + (", as it stood at the last reset." if at_reset else "."))
        spec = replace(spec, premium_frac=frac / 100)
    else:
        common.follow(f"{c.key}:coverage", cover)
        cover = col[0].number_input("Coverage (x the portfolio)", 0.01, 3.0, key=f"{c.key}:coverage",
                                    **common.KEEP, help="Defaults to the portfolio's downside beta.")
    buys, sell_pct = spec.buys_per_month, 0.0
    if spec.mode == "overlay" or spec.budget_base == "anchor":  # a budget of cash is spent at once
        buys = col[1].number_input("Purchases a month", 1, 21, buys, key=f"{c.key}:buys", **common.KEEP,
                                   help="Splits the month's purchase into equal parts on evenly spaced days. With only one, "
                                        "the result hangs on which day it is.")
    if sleeves.sliceable(spec):
        sell_pct = col[0].number_input(
            "Crash sales from (% of the way to the strike)", 0.0, 100.0, (spec.sell_from or 0.0) * 100, 5.0,
            key=f"{c.key}:slices", **common.KEEP, help=(
                "In a crash, sells each put in five equal parts as the S&P 500 falls from this share of the way to its strike "
                "down to the strike. The money buys your portfolio. 100 = all at the strike. 0 = hold to the scheduled sale."))
    mon = col[1].number_input("Take profit at (x cost)", 0.0, 100.0, spec.monetize_mult or 0.0,
                              key=f"{c.key}:monetize", **common.KEEP,
                              help="Sells an option once it is worth this many times what it cost and buys a new one. 0 = "
                                   "never; otherwise above 1. Not together with crash sales.")
    return replace(c, spec=replace(spec, buys_per_month=int(buys), sell_from=sell_pct / 100 or None,
                                   monetize_mult=mon or None),
                   rebalance=reb), cover


p, core = common.require_portfolio("Candidates")
s, mkt = common.settings(), common.market()
spx_r = mkt["spxtr"].pct_change()
with st.spinner("Diagnosing the portfolio..."):
    diag = metrics.diagnose(core, spx_r, p, mkt)

short = catalog.suggest(diag | {"r2": core.corr(spx_r) ** 2})
common.follow("picks", [k for k, _ in short])
test = common.panel("Havens to test", "Picked from the portfolio's downside beta and concentration. Add or remove any.")
picks = test.multiselect("Havens to test", list(CANDIDATES), format_func=lambda k: CANDIDATES[k].name, key="picks",
                         **common.KEEP, label_visibility="collapsed")
go = test.container()  # the button, above the parameters it reads
with st.expander("Why these"):
    common.table(pd.DataFrame([(CANDIDATES[k].name, why) for k, why in short], columns=["haven", "why"]), "haven")
edited = []
chain_dir = data.data_dir() / "chains"
files = sorted(f.name for f in chain_dir.glob("*") if f.suffix.lower() in (".csv", ".zip")) if chain_dir.is_dir() else []
if st.session_state.get("chain", "") not in ("", *files):  # a kept choice whose file is gone
    st.session_state["chain"] = ""
with st.expander("Parameters"):
    chain = st.selectbox("Option prices", ["", *files], key="chain", **common.KEEP,
                         format_func=lambda f: f"real quotes: {f}" if f else "modelled",
                         help=f"{common.MODELLED} For real end-of-day quotes, put a vendor's CSV or zip file in {chain_dir}.")
    for tab, k in zip(st.tabs([CANDIDATES[k].name for k in picks]) if picks else (), picks):
        with tab:
            edited.append(edit(CANDIDATES[k], s, diag["downside_beta"]))
chain_path = str(chain_dir / chain) if chain else None
inputs = {c.key: common.eval_args(c, s, cover, chain_path) for c, cover in edited}

if go.button("Evaluate", type="primary", key="evaluate", disabled=not edited):
    done, bar = {}, go.progress(0.0)
    for i, (k, args) in enumerate(inputs.items()):
        name = CANDIDATES[k].name
        bar.progress(i / len(inputs), text=f"{name} ({i + 1} of {len(inputs)})")
        try:
            row = common.evaluate_cached(core, *args)
        except (ValueError, KeyError) as e:
            st.warning(f"{name}: not evaluated ({e})")
            continue
        done[k] = {"args": args, "row": row}
    bar.empty()
    st.session_state.update(evaluated=done, evaluated_on=(common.fingerprint(core), dict(s)),
                            evaluated_args=inputs)

ev = common.evaluated(core)
if ev:
    if inputs != st.session_state.get("evaluated_args"):
        st.warning("Choices changed since the last Evaluate. These results are the earlier ones.")
    table = catalog.rank([e["row"] for e in ev.values()])
    keys = table["candidate"].tolist()  # best first
    table["candidate"] = [CANDIDATES[k].name for k in keys]
    table["robustness"] = table["robustness"].map(plain)
    table["beats_deleverage"] = np.where(table["d_cagr_vs_dd_matched_cash_bp"].isna(), "n/a",
                                         np.where(table["beats_deleverage"], "yes", "no"))
    held = pd.DataFrame([common.held(ev[k]["row"]) for k in keys]).assign(
        candidate=table["candidate"], verdict=table["verdict"], sample_start=table["sample_start"],
        why=[common.reason(ev[k]["row"]) for k in keys], put_based=[k in catalog.PUT_BASED for k in keys])
    held["weight held"], held["held_bp"] = held["w_eval"], held["d_cagr_bp"]
    counts = table["verdict"].map(common.VERDICT).value_counts()
    results = common.panel(", ".join(f"{counts.get(v, 0)} {v.lower()}" for v in common.VERDICT.values()
                                     if v != "Too short" or v in counts), key="results", about=(
        f"{common.VERDICT_HELP} "
        + (f"This portfolio's history starts on {core.index[0]:%Y-%m-%d} and the Overview's in 1990, so verdicts can differ. "
           if core.index[0] > pd.Timestamp("1990-01-31") else "")
        + "To compare two havens like for like, set Start in the sidebar to the later of their first dates."))
    with results:
        common.table(styled(held[SUMMARY]), "candidate", column_config=columns(SUMMARY), height="content")
        whole = table.loc[table["w_star"] == 1, "candidate"]
        if len(whole):
            st.caption(f"{', '.join(whole)}: {catalog.REPLACES}", help="Two portfolios compared, not insurance for this one.")
        if table["model_priced"].any():
            common.price_note(core, [e["args"] for e in ev.values() if e["row"]["model_priced"]])
        specs = {k: common.candidate_from_tuple(e["args"].params) for k, e in ev.items()}
        for k, c in specs.items():
            common.launch_note(c, ev[k]["row"]["sample_start"])

    opts = {k: c for k, c in specs.items() if c.spec is not None}  # option sleeves and the TAIL proxy
    bars, plane, by_year, measures, alone, premium, notes, universa = st.tabs([
        "Growth", "Average year", "By year", "All measures", "Haven alone", "Option returns", "Notes", "Universa check"])
    with bars:
        common.plot(charts.haven_bars(held.assign(name=held["candidate"], verdict=held["verdict"].map(common.VERDICT))),
                    key="held", about="Change in the portfolio's growth at the weight in the table above.")
    with plane:
        common.plot(charts.ce_plane(held.assign(verdict=held["verdict"].map(common.VERDICT))), (
            "Shaded: no gain in growth. Left of zero, the haven lowers the average year; such a point can still sit above "
            "the shading, because the portfolio loses less in its bad years. Same weights as the table above."))
    with measures:
        with common.panel("Every measure, on the portfolio"):
            common.table(styled(table[PORTFOLIO_VIEW]), "candidate", column_config=columns(PORTFOLIO_VIEW))
    with alone:
        with common.panel("Each haven on its own"):
            common.table(styled(table[OWN_VIEW]), "candidate", column_config=columns(OWN_VIEW))
    with premium:
        rows = []
        for k, c in opts.items():
            a, row = ev[k]["args"], ev[k]["row"]
            rop = np.nan
            # a band also refills between the calendar's dates, which return_on_premium cannot see
            if c.kind == "option" and c.spec.mode == "premium" and Policy(*a.policy).band is None:
                sleeve, cal = common.sleeve_cached(core, a.params, a.pricing, a.chain_path, a.cover)
                rop = catalog.return_on_premium(sleeve, mkt["rf"], cal)
            point = catalog.ce_point(row)
            rows.append({"candidate": c.name, "weight held": point["w_eval"],
                         "portfolio dCAGR (bp/yr)": point["d_cagr_bp"],
                         "sleeve CAGR (on sleeve capital)": row["critic_sleeve_cagr"], "net return on premium": rop})
        if rows:
            with common.panel("One result, three bases", (
                    "The same hedge measured on the portfolio, on the money set aside for it and on the premium spent. Only the "
                    "first says whether it helped. The premium is a small base, so its return looks large either way.")):
                common.table(styled(pd.DataFrame(rows)), "candidate", column_config=columns(list(rows[0])))
        else:
            st.caption("No option hedges in this run")
    with by_year:
        for tab, (k, e) in zip(st.tabs([CANDIDATES[k].name for k in ev]), ev.items()):
            with tab:
                nav, w = e["row"]["_nav"], e["row"]["w_scores"]
                years = metrics.full_year_returns(nav[[0.0, w]])
                if years.empty:
                    st.caption("No full calendar year in the sample")
                    continue
                spx = metrics.full_year_returns(mkt["spxtr"].reindex(nav.index).ffill())
                haven = scenarios.implied_haven(years[0.0], years[w], w)
                common.plot(charts.payoff_scatter(haven, spx, CANDIDATES[k].name), key=f"payoff:{k}", about=(
                    f"The haven's return in each calendar year as the portfolio held it, at {w:.2%}. It is worked back from "
                    "the portfolio's years with and without the haven, so it counts every refill. When the haven is bought "
                    "with a loan, it is the portfolio plus the haven less the loan's cost."))
                if (haven < -1.005).any():
                    st.caption("Some years read below -100%", help=common.BELOW_ALL[e["args"].funding])
    with notes:
        said = table[["candidate"]].assign(note=table["notes"].map(plain).str.split("; ")).explode("note")  # a line each
        with common.panel("What to know about each run"):
            common.table(said[said["note"] != ""].rename(columns={"candidate": "haven"}), "haven")
    with universa:
        if "universa_model" in ev:
            # Universa's model portfolio is 96.67% S&P 500 TR, so the check runs on that core, not the user's
            a = ev["universa_model"]["args"]
            spx_core = common.window(mkt["spxtr"].pct_change().fillna(0.0))
            try:
                with st.spinner("Running 96.67 / 3.33 on the S&P 500 TR..."):
                    sl, cl = common.sleeve_cached(spx_core, a.params, a.pricing, a.chain_path, 1.0)
                    _, nav = common.frontier_cached(spx_core, sl, (0.0, catalog.W_UNIVERSA), cl, a.policy, "carve_out")
                checks = catalog.universa_checks(nav[catalog.W_UNIVERSA], mkt["spxtr"])
                checks["check"] = checks["check"].str.replace("sleeve drag", "cost of the puts")
                with common.panel("Model vs Universa's reported figures", (
                        f"Universa's figures are {catalog.UNIVERSA_LABEL}. Nothing is fitted to them. Ours: the puts evaluated "
                        "above at 3.33%, on the S&P 500 TR whatever portfolio is loaded. n/a where the sidebar's dates miss a "
                        "window.")):
                    common.table(checks.style.format({c: "{:+.1%}" for c in checks if c not in ("check", "label")},
                                                     na_rep="n/a"), "check", column_config={
                                     "check": "period", "universa_reported": "Universa, reported", "ours": "this model",
                                     "gap": "difference", "spx_reported": "S&P 500, reported",
                                     "spx_ours": "S&P 500, this data", "label": None})
            except ValueError as e:
                st.caption(f"Not run: {e}")
        else:
            st.caption("Evaluate Universa model 96.67/3.33 to fill this")
