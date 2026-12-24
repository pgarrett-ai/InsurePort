"""Tests for insureport.sleeves: third Fridays and the roll calendar (Good Friday snap, offsets,
quarterly rolls, months without data, data ending before the roll; month-start rolls keeping
third-Friday expiries), the option sleeve in premium mode (the anchored budget: a share of the NAV
at the last anchor, capped at the cash; the anchor-row harvest selling every leg into cash; the month's
purchase split into weekly ones, each on its own calendar; a put sold in fifths on the way to its strike, on
the day or late, its money in the underlying until the next reset; a carry
series replacing the T-bill accrual; full budget wiped out and refilled each roll, the output
columns, the spread cost on the day after the open, coverage, half budget halving the NAV over 50
rolls with no spurious wipe-out, a crash paying intrinsic at expiry, a Good Friday expiry settling
on Thursday, settlement at the open (Cboe's SOQ proxy) and its settle_px ledger entry, listed-strike
snapping (floor strictly below, ceil at or above, continuous; grid ties up to float noise) and the
open as the strike reference (a missing or all-NaN open column refused), monetization closing at the
bid and re-striking (also under offset rolls), against the net debit of a spread, the long legs'
cost of a net-credit collar and on a roll day), overlay mode (the put financed by selling stock at
coverage 1 and 0.5, premium paid, a custom underlying, a wiped-out stock restarting), short legs
(opened at the bid, bought back at the ask, the negative cash swept into stock), a CLL-like collar
(quarterly put, monthly short call), a three-tranche ladder spending a fraction of its cash,
coverage counting every long leg held, 0 while none is and marked daily between events, the offset and roll-frequency
pass-through (expiries move with offset rolls), rolls before the first usable pricing row skipped, a
NaN input day on a quiet day and on a crash expiry (model inputs carried, spot not) and a
partial-pillar day (not a fallback), the expiry-week return-rounding limit, cash accrual and the
rates, dividends, VIX pillars (VIX1Y on a 13-month put) and smile knobs reaching the pricer, the
term-structure back-fill, a delta-targeted strike, z_cap and beta reaching the quotes and the delta strike,
spec validation, the T-bill sleeve, the par-bond proxy, long/flat time-series momentum and the build
time of a Universa-like sleeve on a 9,000-day panel.

Why: every option-based safe haven in the backtests is one of these return series, so the
accounting (what is paid, when, at which quote) is pinned to values recomputed here from
pricing.quote on small synthetic panels. Pure functions on synthetic inputs, no I/O.
"""

import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from insureport import metrics, pricing, sleeves
from insureport.sleeves import Leg, OptionSpec

S0 = 4000.0
PUT25 = Leg("P", otm=0.25)  # 25% OTM 1-month put held to expiry


def _panel(periods: int = 260, start: str = "2019-01-01", **cols) -> pd.DataFrame:
    """Flat synthetic panel on business days (no holidays): S 4000, every VIX pillar 20, SKEW 130,
    rf = q = 0, spxtr = spx; keyword columns override."""
    df = pd.DataFrame({"spx": S0, "vix": 20.0, "skew": 130.0, "rf": 0.0, "q": 0.0} | cols,
                      index=pd.bdate_range(start, periods=periods))
    for c in ("vix9d", "vix3m", "vix6m", "vix1y"):
        df[c] = df["vix"]
    df["spxtr"] = df["spx"]
    return df


def _quote(leg: dict, t: pd.Timestamp, S: float = S0, vols: tuple = (20.0,) * 5, rf: float = 0.0, q: float = 0.0,
           **kw) -> tuple:
    """(mid, bid, ask) of an attrs["legs"] entry on date t: SKEW 130, VIX pillars `vols` (vix9d, vix,
    vix3m, vix6m[, vix1y]), r = ln(1 + rf), q; kw (m, nu, h, z_cap, beta) passed to pricing.quote."""
    T = (leg["expiry"] - t).days / 365
    return pricing.quote(S, leg["K"], T, pricing.var_swap_vol(T, *vols), 130.0, np.log1p(rf), q, leg["cp"], **kw)


def _nav(df: pd.DataFrame) -> pd.Series:
    """Sleeve NAV (1.0 on the first row; on an event day it is NAV_pre)."""
    return metrics.nav_from_returns(df["ret"])


def _live(legs: list[dict], d: pd.Timestamp) -> list[dict]:
    """Legs held at the close of date d."""
    return [g for g in legs if g["open_date"] <= d and (g["closed_on"] is None or g["closed_on"] > d)]


def test_third_friday_and_roll_dates():
    assert sleeves.third_friday(2019, 4) == pd.Timestamp("2019-04-19")
    assert sleeves.third_friday(2019, 13) == pd.Timestamp("2020-01-17")  # months past 12 roll into the next year
    idx = pd.bdate_range("2019-03-01", "2019-06-28").drop(pd.Timestamp("2019-04-19"))  # Good Friday
    ev = sleeves.roll_dates(idx)
    assert ev.tolist() == pd.to_datetime(["2019-03-15", "2019-04-18", "2019-05-17", "2019-06-21"]).tolist()
    shifted = sleeves.roll_dates(idx, offset_bdays=5)
    assert (idx.get_indexer(shifted) == idx.get_indexer(ev) + 5).all()
    assert sleeves.roll_dates(idx, every_months=3).tolist() == [ev[0], ev[3]]
    # no April dates: no April roll (never snapped back into March); data ending before June's
    # third Friday: no June roll yet
    gap = idx[(idx.month != 4) & (idx < "2019-06-20")]
    assert sleeves.roll_dates(gap).tolist() == [ev[0], ev[2]]


def test_month_start_rolls():
    # addendum section 11 (Rule B): the first trading day of each month; New Year's Day 2019 is a holiday
    idx = pd.bdate_range("2019-01-01", "2019-06-28").drop(pd.Timestamp("2019-01-01"))
    ev = sleeves.roll_dates(idx, when="month_start")
    assert ev.tolist() == pd.to_datetime(["2019-01-02", "2019-02-01", "2019-03-01", "2019-04-01", "2019-05-01",
                                          "2019-06-03"]).tolist()
    assert sleeves.roll_dates(idx, every_months=2, offset_bdays=1, when="month_start").tolist() == pd.to_datetime(
        ["2019-01-03", "2019-03-04", "2019-05-02"]).tolist()
    with pytest.raises(ValueError, match="when"):
        sleeves.roll_dates(idx, when="month_end")
    # a sleeve rolling on month starts keeps third-Friday expiries: a 2-month put bought 02-01 expires 04-19
    spec = OptionSpec((Leg("P", otm=0.30, tenor_months=2, hold_months=2),), premium_frac=0.5, roll_when="month_start")
    df = sleeves.option_sleeve(_panel(periods=120), spec)
    assert df.index[df["event"]].equals(sleeves.roll_dates(_panel(periods=120).index, when="month_start"))
    g = df.attrs["legs"][1]
    assert (g["open_date"], g["expiry"]) == (pd.Timestamp("2019-02-01"), pd.Timestamp("2019-04-19"))
    assert (g["closed_on"], g["close_reason"]) == (pd.Timestamp("2019-04-01"), "roll")  # 18 days left: sold at the bid


def test_anchor_budget_spends_a_share_of_the_nav_at_the_last_anchor():
    # D3: f x NAV at the last anchor, capped at the cash left; the cash budget spends f x the cash instead
    mkt = _panel(periods=200)
    leg = Leg("P", otm=0.25, tenor_months=3)  # a three-tranche ladder held to expiry
    ev = sleeves.roll_dates(mkt.index)
    anchor = pd.DatetimeIndex(["2019-01-01", "2019-04-30"])  # the start, then mid-segment
    df = sleeves.option_sleeve(mkt, OptionSpec((leg,), premium_frac=0.2, budget_base="anchor"), anchors=anchor)
    nav = _nav(df)
    spent = (df["premium_paid"] * nav)[ev]  # B in units of the starting NAV
    base = np.where(ev < anchor[1], 1.0, nav[anchor[1]])
    np.testing.assert_allclose(spent[:6], 0.2 * base[:6], rtol=1e-12)  # from the 7th roll the cash cap binds
    # the cap: 0.45 of the start NAV a roll leaves 0.10 for the third roll and nothing after (rf = 0, the first
    # tranche expires worthless on the fourth)
    capped = sleeves.option_sleeve(mkt, OptionSpec((leg,), premium_frac=0.45, budget_base="anchor"),
                                   anchors=anchor[:1])
    np.testing.assert_allclose((capped["premium_paid"] * _nav(capped))[ev[:4]], [0.45, 0.45, 0.10, 0.0], atol=1e-12)
    # anchors=None: every event is an anchor, so B = f x NAV_pre (marks of the tranches held included)
    every = sleeves.option_sleeve(mkt, OptionSpec((leg,), premium_frac=0.2, budget_base="anchor"))
    np.testing.assert_allclose(every.loc[ev, "premium_paid"], 0.2, rtol=1e-12)
    cash = sleeves.option_sleeve(mkt, OptionSpec((leg,), premium_frac=0.2))
    assert cash.at[ev[1], "premium_paid"] < 0.2  # f x cash < f x NAV once a tranche is held
    with pytest.raises(ValueError, match="budget_base"):
        sleeves.option_sleeve(mkt, OptionSpec((leg,), budget_base="nav"))


def test_harvest_sells_every_leg_into_cash_at_an_anchor():
    # Universa's year-end rebalance: the anchor row sells the ladder at the bid, so the next budget is all cash
    mkt, t = _panel(periods=120), pd.Timestamp("2019-03-29")
    spec = OptionSpec((Leg("P", otm=0.25, tenor_months=3),), premium_frac=0.2, budget_base="anchor",
                      harvest_at_anchor=True)
    df = sleeves.option_sleeve(mkt, spec, anchors=pd.DatetimeIndex([t]))
    nav, ev = _nav(df), sleeves.roll_dates(mkt.index)
    sold = [g for g in df.attrs["legs"] if g["closed_on"] == t]
    assert len(sold) == 3 and {g["close_reason"] for g in sold} == {"harvest"}  # the 01-18, 02-15, 03-15 tranches
    assert df.at[t, "event"] and df.at[t, "coverage"] == 0
    cash = 1 - (df["premium_paid"] * nav)[ev[ev < t]].sum()  # rf = 0
    assert nav[t] == pytest.approx(cash + sum(g["n"] * _quote(g, t)[1] for g in sold), rel=1e-12)
    assert (df["premium_paid"] * nav)["2019-04-19"] == pytest.approx(0.2 * nav[t], rel=1e-12)  # 0.2 x the cash
    held = sleeves.option_sleeve(mkt, replace(spec, harvest_at_anchor=False), anchors=pd.DatetimeIndex([t]))
    assert not held.at[t, "event"] and all(g["closed_on"] != t for g in held.attrs["legs"])  # no harvest: kept


def test_weekly_buys_earn_the_mean_of_the_four_buying_days():
    # one purchase a month makes the result hang on which day it falls. Split in four, five trading days apart, each year's
    # growth is the mean of the four one-day programmes' (same budget, everything sold and reset at year-end)
    rng = np.random.default_rng(1)
    mkt = _panel(periods=600)
    mkt["spx"] = mkt["spxtr"] = S0 * np.exp(np.cumsum(rng.normal(0, 0.012, len(mkt))))
    ends = pd.DatetimeIndex(["2019-12-31", "2020-12-31"])
    spec = OptionSpec((Leg("P", otm=0.10, tenor_months=2, hold_months=2),), premium_frac=0.06, budget_base="anchor",
                      roll_when="month_start", harvest_at_anchor=True)

    def growth(spec: OptionSpec, offset: int = 0) -> np.ndarray:
        nav = _nav(sleeves.option_sleeve(mkt, spec, offset_bdays=offset, anchors=ends))
        return np.diff(np.log(nav[[mkt.index[0], *ends]]))

    one = [np.exp(growth(spec, k)) for k in (0, 5, 10, 15)]
    assert np.ptp(one, axis=0).max() > 0.1  # the day matters: over 10 points of the sleeve in one of the years
    weekly = sleeves.option_sleeve(mkt, replace(spec, buys_per_month=4), anchors=ends)
    np.testing.assert_allclose(np.exp(growth(replace(spec, buys_per_month=4))), np.mean(one, axis=0), rtol=1e-12)
    # each purchase keeps the tenor and the holding period of its own day
    first = [g for g in weekly.attrs["legs"] if g["open_date"] < pd.Timestamp("2019-02-01")]
    assert (mkt.index.get_indexer([g["open_date"] for g in first]) == [0, 5, 10, 15]).all()
    rolls = [sleeves.roll_dates(mkt.index, offset_bdays=k, when="month_start")[2] for k in (0, 5, 10, 15)]
    assert [g["closed_on"] for g in first] == rolls


def test_weekly_overlay_builds_a_full_hedge_in_quarters():
    mkt = _panel(periods=120)
    df = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.05),), mode="overlay", coverage=0.8, buys_per_month=4))
    ev = np.flatnonzero(df["event"])
    np.testing.assert_allclose(df["coverage"].iloc[ev[:4]], [0.2, 0.4, 0.6, 0.8], rtol=0.02)
    assert df["coverage"].iloc[ev[4:-4]].between(0.78, 0.82).all()  # each week's quarter replaces the month-old one


def test_monetized_weekly_buys_keep_their_own_calendar():
    # a 40% fall pays every tranche at once; the re-opened puts keep their own roll days and spend one month's budget
    mkt = _panel(periods=120)
    t = mkt.index[45]
    mkt.loc[mkt.index >= t, ["spx", "spxtr"]] = 0.6 * S0
    spec = OptionSpec((Leg("P", otm=0.25),), premium_frac=0.2, budget_base="anchor", monetize_mult=5.0, buys_per_month=4)
    legs = sleeves.option_sleeve(mkt, spec, anchors=mkt.index[:1]).attrs["legs"]
    sold = [g for g in legs if g["close_reason"] == "monetize"]
    again = [g for g in legs if g["open_date"] == t]
    assert len(sold) == len(again) == 4 and {g["closed_on"] for g in sold} == {t}
    assert sorted(g["close_date"] for g in again) == sorted(g["close_date"] for g in sold)
    assert sum(g["n"] * g["unit_cost"] for g in again) == pytest.approx(0.2, rel=1e-9)


# a 30% OTM put bought on the month's first day and sold in slices from half-way to its strike
SLICED = OptionSpec((Leg("P", otm=0.30, tenor_months=2, hold_months=2),), premium_frac=0.06, budget_base="anchor",
                    roll_when="month_start", harvest_at_anchor=True, sell_from=0.5)


def _slide(periods: int, daily: float = 0.98) -> pd.DataFrame:
    """_panel whose index falls by the same share every day from the first row."""
    mkt = _panel(periods=periods)
    mkt["spx"] = mkt["spxtr"] = S0 * daily ** np.arange(periods)
    return mkt


@pytest.mark.parametrize("lag", [0, 1])
def test_slices_sell_a_fifth_at_each_level_and_buy_the_portfolio(lag):
    # one purchase, a 2%-a-day slide: a fifth goes at the bid at the first close at or below each of five levels, 15%,
    # 18.75%, 22.5%, 26.25% and 30% under the purchase day (or a day late), and the money buys the underlying at that close
    mkt = _slide(22)
    df = sleeves.option_sleeve(mkt, SLICED, anchors=mkt.index[:1], sell_lag=lag)
    S = mkt["spx"]
    days = [S.index[np.argmax((S <= S0 * (1 - 0.30 * d)).to_numpy()) + lag] for d in (0.5, 0.625, 0.75, 0.875, 1.0)]
    (g,) = df.attrs["legs"]
    n = 0.06 / _quote(g, S.index[0])[2]
    stock = 0.94 + sum(n / 5 * _quote(g, t, S[t])[1] * S / S[t] * (S.index >= t) for t in days)
    left = 1 - sum((S.index >= t) / 5 for t in days)
    want = stock + n * left * np.array([_quote(g, t, S[t])[0] for t in S.index])
    np.testing.assert_allclose(_nav(df).iloc[1:], want.iloc[1:], rtol=1e-12)
    assert (g["sold_early"], g["closed_on"], g["close_reason"]) == (pytest.approx(1.0), days[-1], "slices")
    # a slice is no reset: the portfolio must not shrink the puts still held
    assert df.index[df["event"]].tolist() == [S.index[0]]
    assert np.isclose(df["coverage"].to_numpy(), (n * left * S / _nav(df)).to_numpy())[1:].all()


def test_slices_leave_the_rest_for_the_scheduled_sale():
    # the slide stops 20% down: the levels at 15% and 18.75% sold two fifths, a bounce sells nothing more
    mkt = _slide(60)
    mkt.loc[mkt.index[11]:, ["spx", "spxtr"]] = 0.80 * S0
    mkt.loc[mkt.index[15]:, ["spx", "spxtr"]] = 0.95 * S0
    g = sleeves.option_sleeve(mkt, SLICED, anchors=mkt.index[:1]).attrs["legs"][0]
    assert (g["sold_early"], g["close_reason"]) == (pytest.approx(0.4), "roll")
    assert g["closed_on"] == pd.Timestamp("2019-03-01")


def test_slice_money_goes_back_to_cash_at_the_reset():
    # everything is sold in the slide and nothing is bought after it; from the reset on a rally moves the sleeve no more
    mkt = _slide(22)
    end = mkt.index[19]
    mkt.loc[mkt.index[20]:, ["spx", "spxtr"]] = S0
    df = sleeves.option_sleeve(mkt, SLICED, anchors=pd.DatetimeIndex([mkt.index[0], end]))
    assert df.at[mkt.index[19], "ret"] < 0 and df["event"][end]  # still stock on the day itself
    np.testing.assert_allclose(df["ret"].iloc[20:], 0.0, atol=1e-15)


def test_every_weekly_purchase_has_its_own_levels_and_overlays_buy_stock_with_the_slices():
    mkt = _slide(40, 0.985)
    legs = sleeves.option_sleeve(mkt, replace(SLICED, buys_per_month=4), anchors=mkt.index[:1]).attrs["legs"]
    first = [g for g in legs if g["open_date"] < mkt.index[20]]
    at = mkt.index.get_indexer([g["closed_on"] for g in first]) - mkt.index.get_indexer([g["open_date"] for g in first])
    assert len(first) == 4 and set(at) == {24}  # 0.985 ** 24 is the first close 30% under the purchase day
    # overlay: the fifths become stock, so the hedge shrinks by a fifth of its size at each level
    ov = sleeves.option_sleeve(_slide(16, 0.99), OptionSpec((Leg("P", otm=0.10, tenor_months=2, hold_months=2),),
                                                         mode="overlay", roll_when="month_start", sell_from=0.5))
    n = ov["coverage"] * _nav(ov) / _slide(16, 0.99)["spx"]
    np.testing.assert_allclose((n / n.iloc[0]).round(6).unique(), [1.0, 0.8, 0.6, 0.4, 0.2, 0.0], atol=1e-6)


def test_carry_replaces_the_t_bill_accrual():
    # the TAIL proxy's cash is a Treasury: before the first roll (01-18) the sleeve grows with carry, not rf
    mkt = _panel(periods=30, rf=0.05)
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,), premium_frac=0.01), carry=pd.Series(0.001, mkt.index))
    np.testing.assert_allclose(df["ret"][:"2019-01-17"].iloc[1:], 0.001, rtol=1e-12)


def test_premium_full_budget_is_wiped_out_and_refilled_each_roll():
    mkt = _panel()
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)))
    ev = sleeves.roll_dates(mkt.index)
    assert df.index.equals(mkt.index) and df.index[df["event"]].equals(ev)
    assert list(df.columns) == ["ret", "event", "premium_paid", "coverage", "fallback_quotes"]
    assert df["event"].dtype == bool and df["fallback_quotes"].dtype.kind == "i"
    assert df.at[ev[0], "ret"] == 0.0 and (df.loc[ev[1:], "ret"] == -1.0).all()
    assert (df.loc[ev, "premium_paid"] == 1.0).all() and (df.loc[~df["event"], "premium_paid"] == 0).all()
    legs = df.attrs["legs"]
    assert [g["open_date"] for g in legs] == ev.tolist()
    assert [g["close_reason"] for g in legs] == ["expiry"] * (len(ev) - 1) + [None]
    for g in legs:  # the spread is paid on the day after the open: n = 1 / ask, NAV = n * mid
        t = g["open_date"]
        nxt = mkt.index[mkt.index.get_loc(t) + 1]
        ask = _quote(g, t)[2]
        assert g["K"] == 0.75 * S0 and g["unit_cost"] == pytest.approx(ask, rel=1e-12)
        assert df.at[t, "coverage"] == pytest.approx(S0 / ask, rel=1e-12)  # N S / NAV_post, N = 1 / ask
        assert df.at[nxt, "ret"] == pytest.approx(_quote(g, nxt)[0] / ask - 1, abs=1e-9)


def test_premium_half_budget_halves_nav_each_roll():
    # 50 rolls: NAV_pre falls to 0.5^49 ~ 1.8e-15, below WIPED_OUT, but never by 1 - 1e-12 since the last roll
    df = sleeves.option_sleeve(_panel(periods=1100), OptionSpec((PUT25,), premium_frac=0.5))
    pre = _nav(df)[df["event"]].to_numpy()  # NAV_pre on each roll
    assert pre[-1] < sleeves.WIPED_OUT and (df["ret"] > -1).all()
    np.testing.assert_allclose(pre[1:] / pre[:-1], 0.5, rtol=1e-9)


def test_crash_put_pays_intrinsic_at_expiry():
    mkt = _panel(periods=60)
    mkt.loc[mkt.index > "2019-01-25", ["spx", "spxtr"]] = 0.6 * S0  # after the 01-18 open, through expiry
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)))
    first = df.attrs["legs"][0]
    expiry = pd.Timestamp("2019-02-15")
    assert first["open_date"] == pd.Timestamp("2019-01-18") and first["K"] == 0.75 * S0
    assert first["expiry"] == expiry and first["closed_on"] == expiry and first["close_reason"] == "expiry"
    pre = _nav(df)[expiry]
    assert pre == pytest.approx(0.0 + first["n"] * 0.15 * S0, rel=1e-12)  # C = 0 at f = 1, rf = 0
    cost = first["n"] * first["unit_cost"]  # the whole unit NAV
    assert cost == pytest.approx(1.0, rel=1e-12)
    assert pre / cost == pytest.approx(0.15 * S0 / first["unit_cost"], rel=1e-12)


def test_good_friday_expiry_settles_on_thursday():
    mkt = _panel(periods=60, start="2019-03-01").drop(pd.Timestamp("2019-04-19"))  # Good Friday
    mkt.loc[mkt.index >= "2019-04-01", ["spx", "spxtr"]] = 2800.0
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)))
    g, thu = df.attrs["legs"][0], pd.Timestamp("2019-04-18")
    assert g["expiry"] == pd.Timestamp("2019-04-19") and g["closed_on"] == thu and g["close_reason"] == "expiry"
    assert _nav(df)[thu] == pytest.approx(g["n"] * (3000 - 2800), rel=1e-12)  # intrinsic on Thursday's close, C = 0


def test_settle_at_the_open():
    # hand case: K 100 (ceil of 0.95 x 104 = 98.8), expiry close 90, open 95: settles at 5 at the open, 10 at the close
    mkt = _panel(periods=60, spx=104.0)
    mkt["spx_open"] = mkt["spx"]
    expiry = pd.Timestamp("2019-02-15")
    mkt.loc[expiry, ["spx", "spx_open"]] = [90.0, 95.0]
    leg = Leg("P", otm=0.05, strike_rule="ceil")
    for settle, px in (("open", 95.0), ("close", 90.0)):
        df = sleeves.option_sleeve(mkt, OptionSpec((leg,), settle=settle))
        g = df.attrs["legs"][0]
        assert g["K"] == 100.0 and g["closed_on"] == expiry and g["close_reason"] == "expiry"
        assert g["settle_px"] == px and _nav(df)[expiry] == pytest.approx(g["n"] * (100 - px), rel=1e-12)  # C = 0
        assert df.attrs["legs"][-1]["settle_px"] is None  # expires after the data ends
        # either way the roll's new leg still opens at the close: strike off 90, priced at 90
        new = df.attrs["legs"][1]
        assert new["open_date"] == expiry and new["K"] == 90.0  # ceil(85.5)
        assert new["unit_cost"] == pytest.approx(_quote(new, expiry, 90.0)[2], rel=1e-12)


def test_strike_rules_snap_to_the_grid():
    # floor: the largest grid multiple strictly below the target; ceil: the smallest at or above
    assert (sleeves._snap(4982.3, "floor", 5.0), sleeves._snap(4982.3, "ceil", 5.0)) == (4980.0, 4985.0)
    assert sleeves._snap(4982.3, "continuous", 5.0) == 4982.3
    assert (sleeves._snap(4980.0, "floor", 5.0), sleeves._snap(4980.0, "ceil", 5.0)) == (4975.0, 4980.0)  # on the grid
    assert sleeves._snap(8392.26, "ceil", 10.0) == 8400.0
    # 2700 x 1.1 = 2970.0000000000005: on the grid up to float noise
    assert (sleeves._snap(2700 * 1.1, "floor", 5.0), sleeves._snap(2700 * 1.1, "ceil", 5.0)) == (2965.0, 2970.0)
    mkt = _panel(periods=30, spx=4982.3 / 0.95)  # K_target = 0.95 S = 4982.3
    for rule, K in (("floor", 4980.0), ("ceil", 4985.0), ("continuous", 4982.3)):
        g = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.05, strike_rule=rule),))).attrs["legs"][0]
        assert g["K"] == pytest.approx(K, rel=1e-12)
    g = sleeves.option_sleeve(mkt, OptionSpec((Leg("C", otm=0.10, qty=-1.0, strike_rule="ceil"),), mode="overlay"))
    assert g.attrs["legs"][0]["K"] == 5770.0  # 1.10 S = 5768.98


def test_strike_reference_at_the_open():
    mkt = _panel(periods=30)
    mkt["spx_open"] = 1.01 * S0  # the open 1% above the close
    leg = Leg("P", otm=0.05, ref="open")
    g = sleeves.option_sleeve(mkt, OptionSpec((leg,))).attrs["legs"][0]
    assert g["K"] == pytest.approx(0.95 * 1.01 * S0, rel=1e-12)
    assert g["unit_cost"] == pytest.approx(_quote(g, g["open_date"])[2], rel=1e-12)  # bought at the close all the same
    mkt.loc[g["open_date"], "spx_open"] = np.nan  # no open print: the row's close
    assert sleeves.option_sleeve(mkt, OptionSpec((leg,))).attrs["legs"][0]["K"] == pytest.approx(0.95 * S0, rel=1e-12)
    # the open is needed, and absent: no column, or no values (a failed ^GSPC Open fetch would otherwise strike and
    # settle every roll at the close)
    for spec in (OptionSpec((leg,)), OptionSpec((PUT25,), settle="open")):
        for bare in (_panel(periods=30), _panel(periods=30, spx_open=np.nan)):
            with pytest.raises(ValueError, match="spx_open"):
                sleeves.option_sleeve(bare, spec)


def test_monetize_sells_at_the_bid_and_restrikes():
    mkt = _panel(periods=60)
    hit = pd.Timestamp("2019-01-31")
    mkt.loc[mkt.index >= hit, ["spx", "spxtr"]] = 3200.0
    spec = OptionSpec((Leg("P", otm=0.25, tenor_months=2, hold_months=1),), monetize_mult=2.0)
    df = sleeves.option_sleeve(mkt, spec)
    assert df.index[df["event"]].tolist() == pd.to_datetime(["2019-01-18", "2019-01-31", "2019-02-15", "2019-03-15"]).tolist()
    old, new = [g for g in df.attrs["legs"] if hit in (g["open_date"], g["closed_on"])]
    assert old["open_date"] == pd.Timestamp("2019-01-18") and old["close_reason"] == "monetize"
    assert _quote(old, hit, 3200.0)[0] >= 2 * old["unit_cost"] > _quote(old, hit - pd.Timedelta(days=1))[0]
    assert _nav(df)[hit] == pytest.approx(old["n"] * _quote(old, hit, 3200.0)[1], rel=1e-12)  # C = 0: the bid proceeds
    # fresh package: strike off that day's S and expiry from that month, closed at the next scheduled roll
    assert new["K"] == 0.75 * 3200.0 and new["expiry"] == pd.Timestamp("2019-03-15")
    assert new["close_date"] == old["close_date"] == new["closed_on"] == pd.Timestamp("2019-02-15")
    # both closed before their 03-15 expiry (inside the data): no settlement price
    assert (old["settle_px"], new["settle_px"], new["close_reason"]) == (None, None, "roll")
    # offset rolls (02-01, 03-01, 03-29): a 02-12 re-strike reads its month 10 rows earlier (01-29, January),
    # so it expires on March's shifted roll, after its close
    mkt.loc[mkt.index >= hit, ["spx", "spxtr"]] = S0
    mkt.loc[mkt.index >= "2019-02-12", ["spx", "spxtr"]] = 3200.0
    new = next(g for g in sleeves.option_sleeve(mkt, spec, offset_bdays=10).attrs["legs"]
               if g["open_date"] == pd.Timestamp("2019-02-12"))
    assert new["expiry"] == pd.Timestamp("2019-03-29") > new["close_date"] == pd.Timestamp("2019-03-01")


def test_monetize_put_spread_against_the_net_debit():
    vols = (35.0,) * 4
    mkt = _panel(periods=60, vix=35.0)
    k = np.maximum(np.arange(60) - mkt.index.get_loc(pd.Timestamp("2019-01-18")), 0)
    mkt["spx"] = S0 * 0.995**k  # a 0.5%-a-day slide from the 01-18 open
    spec = OptionSpec((Leg("P", otm=0.10, tenor_months=2, hold_months=1),
                       Leg("P", otm=0.20, tenor_months=2, hold_months=1, qty=-1.0)), monetize_mult=2.0)
    df = sleeves.option_sleeve(mkt, spec)
    long, short = df.attrs["legs"][:2]
    assert long["n"] * long["unit_cost"] + short["n"] * short["unit_cost"] == pytest.approx(1.0, rel=1e-12)  # net debit
    days = mkt.index[(mkt.index > long["open_date"]) & (mkt.index < pd.Timestamp("2019-02-15"))]
    mark = np.array([long["n"] * _quote(long, d, mkt.at[d, "spx"], vols)[0] for d in days])
    hit = days[np.argmax(mark >= 2.0)]  # the first day the long leg is worth 2x the net debit
    assert mark.max() < 2 * long["n"] * long["unit_cost"]  # 2x the long leg's own cost is never reached
    assert df.index[df["event"]][1] == hit and long["closed_on"] == short["closed_on"] == hit
    assert long["close_reason"] == short["close_reason"] == "monetize"


def test_monetize_net_credit_collar_against_the_long_legs_cost():
    mkt = _panel(periods=60)
    k = np.maximum(np.arange(60) - mkt.index.get_loc(pd.Timestamp("2019-01-18")), 0)
    mkt["spx"] = S0 * 0.99**k  # a 1%-a-day slide from the 01-18 open
    spec = OptionSpec((Leg("P", otm=0.05), Leg("C", otm=0.01, qty=-1.0)), mode="overlay", monetize_mult=3.0)
    df = sleeves.option_sleeve(mkt, spec)
    put, call = df.attrs["legs"][:2]
    assert put["unit_cost"] < call["unit_cost"]  # u = ask_put - bid_call < 0: a net credit
    days = mkt.index[(mkt.index > put["open_date"]) & (mkt.index < pd.Timestamp("2019-02-15"))]
    hit = days[np.argmax([_quote(put, d, mkt.at[d, "spx"])[0] >= 3 * put["unit_cost"] for d in days])]
    assert df.index[df["event"]][1] == hit and put["closed_on"] == call["closed_on"] == hit
    assert put["close_reason"] == call["close_reason"] == "monetize"


def test_roll_day_monetizes_the_legs_held_over_it():
    mkt = _panel(periods=120)
    roll = pd.Timestamp("2019-03-15")
    mkt.loc[mkt.index >= roll, "spx"] = 0.7 * S0  # the crash lands on the third tranche's roll
    spec = OptionSpec((Leg("P", otm=0.25, tenor_months=3),), premium_frac=0.3, monetize_mult=3.0)
    df = sleeves.option_sleeve(mkt, spec)
    legs = df.attrs["legs"]
    assert df.index[df["event"]].equals(sleeves.roll_dates(mkt.index))  # harvested on the roll, not the day after
    cashed = [g for g in legs if g["close_reason"] == "monetize"]
    assert [g["open_date"] for g in cashed] == pd.to_datetime(["2019-01-18", "2019-02-15"]).tolist()
    assert all(g["closed_on"] == roll for g in cashed)
    bids = sum(g["n"] * _quote(g, roll, 0.7 * S0)[1] for g in cashed)
    assert _nav(df)[roll] == pytest.approx(0.7**2 + bids, rel=1e-12)  # cash after two 30% budgets + the bid proceeds
    # one package: the scheduled tranche plus the two re-opened ones, which keep their rolls; B = 0.3 C = 0.3 NAV_pre
    new = [g for g in legs if g["open_date"] == roll]
    assert [g["close_date"] for g in new] == [None, *(g["close_date"] for g in cashed)]  # None: past the data
    assert all(g["K"] == 0.75 * (0.7 * S0) and g["n"] == new[0]["n"] for g in new)
    assert df.at[roll, "premium_paid"] == pytest.approx(0.3, rel=1e-12)


def test_overlay_finances_the_put_by_selling_stock():
    mkt = _panel()
    for cov in (1.0, 0.5):
        df = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.05),), mode="overlay", coverage=cov))
        nav, ev, legs = _nav(df), df.index[df["event"]], df.attrs["legs"]
        for a, b, g in zip(ev[:-1], ev[1:], legs):  # the put expires worthless, so NAV_pre shrinks by the financing
            assert nav[b] / nav[a] == pytest.approx(1 / (1 + cov * _quote(g, a)[2] / S0), abs=1e-9)
        for a, g in zip(ev, legs):  # u = ask / S: A = NAV_pre / (1 + cov u), N = cov A / S, premium cov A u / NAV
            u = _quote(g, a)[2] / S0
            assert g["n"] == pytest.approx(cov * nav[a] / (1 + cov * u) / S0, rel=1e-12)
            assert df.at[a, "coverage"] == pytest.approx(cov / (1 + cov * u), abs=1e-12)
            assert df.at[a, "premium_paid"] == pytest.approx(cov * u / (1 + cov * u), abs=1e-12)
        assert (df.loc[: ev[0], "coverage"].iloc[:-1] == 0).all()
    spec = OptionSpec((Leg("P", otm=0.05),), mode="overlay")
    # an underlying that loses everything empties the stock; the put then expires worthless and the next
    # roll restarts from unit capital
    crash = pd.Series(0.0, mkt.index)
    crash.iloc[mkt.index.get_loc(ev[0]) + 3] = -1.0
    dead = sleeves.option_sleeve(mkt, spec, underlying=crash)
    u = _quote(dead.attrs["legs"][1], ev[1])[2] / S0
    assert dead.at[ev[1], "ret"] == -1.0 and dead.at[ev[1], "coverage"] == pytest.approx(1 / (1 + u), abs=1e-12)
    # an underlying earning 1% a day grows the stock between rolls; the put still marks on flat spx
    up = sleeves.option_sleeve(mkt, spec, underlying=pd.Series(0.01, mkt.index))
    nav, g = _nav(up), up.attrs["legs"][1]
    t = g["open_date"]
    stock = nav[t] / (1 + _quote(g, t)[2] / S0)  # A after selling stock for the put
    assert g["n"] == pytest.approx(stock / S0, rel=1e-12)
    for k, d in enumerate(mkt.index[(mkt.index > t) & (mkt.index < ev[2])], start=1):
        assert nav[d] == pytest.approx(stock * 1.01**k + g["n"] * _quote(g, d)[0], rel=1e-12)


def test_short_leg_opens_at_the_bid_and_is_bought_back_at_the_ask():
    mkt = _panel()
    spec = OptionSpec((Leg("P", otm=0.05), Leg("C", otm=0.10, tenor_months=2, hold_months=1, qty=-1.0)), mode="overlay")
    df = sleeves.option_sleeve(mkt, spec)
    (a, b), (put, call) = df.index[df["event"]][:2], df.attrs["legs"][:2]
    bid = _quote(call, a)[1]
    assert put["cp"] == "P" and call["unit_cost"] == pytest.approx(bid, rel=1e-12)
    stock = 1 / (1 + (_quote(put, a)[2] - bid) / S0)  # A after financing u = ask_put - bid_call
    assert call["n"] == -put["n"] == pytest.approx(-stock / S0, rel=1e-12)
    assert call["closed_on"] == b and call["close_reason"] == "roll"  # a month before its expiry
    assert _nav(df)[b] == pytest.approx(stock + call["n"] * _quote(call, b)[2], rel=1e-12)  # the put expired worthless
    # the buy-back left C < 0; it is swept into the stock before financing the next package
    put2, call2 = df.attrs["legs"][2:4]
    u = (_quote(put2, b)[2] - _quote(call2, b)[1]) / S0
    assert put2["n"] == pytest.approx(_nav(df)[b] / (1 + u) / S0, rel=1e-12)


def test_collar_quarterly_put_and_monthly_short_call():
    mkt = _panel()
    spec = OptionSpec(
        (Leg("P", otm=0.05, tenor_months=3, hold_months=3, every_months=3), Leg("C", otm=0.10, qty=-1.0)),
        mode="overlay",
    )
    df = sleeves.option_sleeve(mkt, spec)
    ev, legs = df.index[df["event"]], df.attrs["legs"]
    puts, calls = [g for g in legs if g["cp"] == "P"], [g for g in legs if g["cp"] == "C"]
    assert [g["open_date"] for g in puts] == ev[::3].tolist()
    assert [g["closed_on"] for g in puts[:-1]] == ev[3::3].tolist()
    assert [g["open_date"] for g in calls] == ev.tolist()
    assert [g["closed_on"] for g in calls[:-1]] == ev[1:].tolist()
    assert calls[0]["n"] == -puts[0]["n"] < 0 and calls[0]["K"] == pytest.approx(1.1 * S0, rel=1e-12)
    for d in mkt.index:
        live = [g["cp"] for g in _live(legs, d)]
        assert live.count("P") <= 1 and live.count("C") <= 1
    # a call-only roll: u is the new call's bid alone, the held put stays out of the package
    a = ev[1]
    bid = _quote(calls[1], a)[1]
    assert calls[1]["unit_cost"] == pytest.approx(bid, rel=1e-12)
    stock_and_cash = _nav(df)[a] - puts[0]["n"] * _quote(puts[0], a)[0]
    assert calls[1]["n"] == pytest.approx(-stock_and_cash / (1 - bid / S0) / S0, rel=1e-12)


def test_ladder_holds_three_tranches():
    df = sleeves.option_sleeve(_panel(), OptionSpec((Leg("P", otm=0.25, tenor_months=3),), premium_frac=0.3))
    ev, legs = df.index[df["event"]], df.attrs["legs"]
    assert [len(_live(legs, e)) for e in ev] == [1, 2] + [3] * (len(ev) - 2)
    assert [sum(g["closed_on"] == e for g in legs) for e in ev] == [0, 0, 0] + [1] * (len(ev) - 3)
    for e in ev:  # coverage counts every tranche held, not the newest one
        assert df.at[e, "coverage"] == pytest.approx(S0 * sum(g["n"] for g in _live(legs, e)) / _nav(df)[e], rel=1e-12)
    # the budget is 30% of CASH, not NAV: worthless expiries and rf = 0 leave 0.7^k cash before roll k
    budget = df.loc[ev, "premium_paid"] * _nav(df)[ev]
    np.testing.assert_allclose(budget, 0.3 * 0.7 ** np.arange(len(ev)), rtol=1e-12)


def test_coverage_counts_the_put_held_over_a_roll_with_no_budget():
    df = sleeves.option_sleeve(_panel(), OptionSpec((Leg("P", otm=0.10, tenor_months=2),)))  # f = 1, to expiry
    ev, legs = df.index[df["event"]], df.attrs["legs"]
    # every other roll all the NAV is in the put bought the roll before: nothing opens (no zero-size leg),
    # and coverage is the held put's notional, n S / (n mid) = S / mid
    assert [g["open_date"] for g in legs] == ev[::2].tolist()
    for a, g in zip(ev[1::2], legs):
        assert df.at[a, "premium_paid"] == 0 and df.at[a, "coverage"] == pytest.approx(S0 / _quote(g, a)[0], rel=1e-12)


def test_coverage_is_zero_while_no_legs_are_open():
    df = sleeves.option_sleeve(_panel(), OptionSpec((Leg("P", otm=0.25, every_months=2),)))  # every other roll
    ev, legs = df.index[df["event"]], df.attrs["legs"]
    assert [g["open_date"] for g in legs] == ev[::2].tolist()
    for g in legs:  # f = 1 on a restarted unit sleeve: N = 1 / ask
        assert df.at[g["open_date"], "coverage"] == pytest.approx(S0 / _quote(g, g["open_date"])[2], rel=1e-12)
    for a, b in zip(ev[1::2], ev[2::2]):  # the put expired on a and nothing is open until b
        assert (df.loc[a:b, "coverage"].iloc[:-1] == 0).all() and df.at[a, "premium_paid"] == 0


def test_coverage_is_marked_daily_between_events():
    # a crash between rolls (2019-02-11, before the 02-15 expiry) puts the put in the money and lifts the NAV:
    # coverage is that day's long notional over that day's NAV, not the last roll's ratio carried forward
    mkt = _panel(spx=np.r_[np.full(29, S0), np.full(231, 0.7 * S0)])
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,), premium_frac=0.5))
    legs, nav, ev = df.attrs["legs"], _nav(df), df.index[df["event"]]
    want = [mkt.at[d, "spx"] * sum(g["n"] for g in _live(legs, d) if g["n"] > 0) / nav[d] for d in mkt.index]
    np.testing.assert_allclose(df["coverage"], want, rtol=1e-12)
    assert ev[0] < pd.Timestamp("2019-02-12") < ev[1]
    assert df.at["2019-02-12", "coverage"] < 0.5 * df.at[ev[0], "coverage"]


def test_offset_and_roll_frequency_reach_the_calendar():
    mkt = _panel()
    spec = OptionSpec((Leg("P", otm=0.05),), mode="overlay")  # PPUT-like: tenor = hold = 1
    for k in (5, 10, 15):
        df = sleeves.option_sleeve(mkt, spec, offset_bdays=k)
        ev, legs = df.index[df["event"]], df.attrs["legs"]
        assert ev.equals(sleeves.roll_dates(mkt.index, offset_bdays=k))
        # the expiries move with the rolls: each leg is held to its expiry, the next roll
        assert [g["expiry"] for g in legs[:-1]] == [g["closed_on"] for g in legs[:-1]] == ev[1:].tolist()
        assert {g["close_reason"] for g in legs[:-1]} == {"expiry"}
    two = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.25, tenor_months=2),), roll_every_months=2))
    ev = two.index[two["event"]]
    assert ev.equals(sleeves.roll_dates(mkt.index, every_months=2))
    assert [g["closed_on"] for g in two.attrs["legs"][:-1]] == ev[1:].tolist()


def test_rolls_before_the_first_usable_inputs_are_skipped():
    mkt = _panel()
    mkt.loc[mkt.index < "2019-02-20", [*sleeves._VOLS, "skew"]] = np.nan
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)))
    # the 01-18 and 02-15 rolls have no model inputs at or before them (none borrowed from later rows)
    assert df.index[df["event"]][0] == pd.Timestamp("2019-03-15") == df.attrs["legs"][0]["open_date"]
    assert (df.loc[:"2019-03-14", "ret"] == 0).all() and (df["fallback_quotes"] == 0).all()  # all cash, rf = 0


def test_nan_input_day_carries_the_model_inputs_not_the_spot():
    mkt = _panel(periods=60)
    bad, roll = pd.Timestamp("2019-01-29"), pd.Timestamp("2019-02-15")  # mid-segment, and the first expiry's roll
    mkt.loc[[bad, roll], "skew"] = np.nan
    mkt.loc["2019-02-05", "vix9d"] = np.nan  # a partial-pillar day: var_swap_vol uses the rest, not a fallback
    mkt.loc[bad, "spx"] = 3800.0
    # in the money before the roll (a worthless mark would round the day's ret to -1 and lose the NAV),
    # then down again on the NaN roll day: yesterday's spot would settle at 200, today's at 600
    mkt.loc[mkt.index >= "2019-02-11", "spx"] = 0.7 * S0
    mkt.loc[mkt.index >= roll, "spx"] = 0.6 * S0
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)))
    first, second = df.attrs["legs"][:2]
    nav = _nav(df)
    assert nav[bad] == pytest.approx(first["n"] * _quote(first, bad, 3800.0)[0], rel=1e-12)  # today's S, SKEW carried
    assert nav[roll] == pytest.approx(first["n"] * 0.15 * S0, rel=1e-12)  # settled at the roll day's own S (C = 0)
    assert second["K"] == 0.75 * (0.6 * S0)
    assert second["unit_cost"] == pytest.approx(_quote(second, roll, 0.6 * S0)[2], rel=1e-12)
    assert df["fallback_quotes"].tolist() == [int(d in (bad, roll)) for d in mkt.index]  # the new leg on the roll


def test_expiry_week_payoff_is_lost_to_return_rounding():
    # pins the ret-rounding limit (ponytail in option_sleeve): under a flat put wing (finite z_cap) a far-OTM
    # put held to expiry at f = 1 and VIX 12 marks below 1e-16 of the day before in expiry week, so ret rounds
    # to -1 and the crash payoff that follows never reaches the compounded NAV
    mkt = _panel(periods=40, vix=12.0)
    mkt.loc[mkt.index >= "2019-02-14", ["spx", "spxtr"]] = 0.7 * S0
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)), m=0.5, z_cap=3.0)
    g = df.attrs["legs"][0]
    assert df.at[pd.Timestamp("2019-02-13"), "ret"] == -1.0  # the mark fell below 1e-16 of the day before
    assert g["closed_on"] == pd.Timestamp("2019-02-15") and g["n"] * (0.75 - 0.7) * S0 > 1000  # settled > 1000x
    assert _nav(df)["2019-02-15"] == 0.0
    # the linear wing (z_cap inf) keeps the mark alive into expiry (-94% on 02-13), so the payoff lands: ~4000x.
    # m 0.5 is c ~0.13 at the panel's SKEW 130
    nav = _nav(sleeves.option_sleeve(mkt, OptionSpec((PUT25,)), m=0.5))
    assert nav["2019-02-13"] > 0 and nav["2019-02-15"] > 100


def test_rates_dividends_and_pillars_reach_cash_and_the_pricer():
    vols = (16.0, 20.0, 22.0, 24.0, 26.0)  # vix9d, vix, vix3m, vix6m, vix1y
    mkt = _panel(rf=0.05, q=0.02)
    mkt["vix9d"], mkt["vix3m"], mkt["vix6m"], mkt["vix1y"] = vols[0], vols[2], vols[3], vols[4]
    mkt["spxtr"] = S0 * 1.0001 ** np.arange(len(mkt))
    kw = {"m": 0.3, "nu": 1.1, "h": 0.0}
    df = sleeves.option_sleeve(mkt, OptionSpec((PUT25,), premium_frac=0.5), **kw)
    (a, b), g = df.index[df["event"]][:2], df.attrs["legs"][0]
    cash = (1 + 0.05 * mkt.index.to_series().diff().dt.days.fillna(0) / 360).cumprod()  # T-bills, actual/360
    nav = _nav(df)
    np.testing.assert_allclose(nav[:a], cash[:a], rtol=1e-12)  # all cash before the first roll
    rates = {"vols": vols, "rf": 0.05, "q": 0.02} | kw
    assert g["unit_cost"] == pytest.approx(_quote(g, a, **rates)[2], rel=1e-12)
    assert g["n"] == pytest.approx(0.5 * cash[a] / g["unit_cost"], rel=1e-12)
    seg = mkt.index[(mkt.index >= a) & (mkt.index < b)]  # half the cash still accrues, plus n mid
    np.testing.assert_allclose(nav[seg], [0.5 * cash[d] + g["n"] * _quote(g, d, **rates)[0] for d in seg], rtol=1e-12)
    # overlay with the default underlying holds spxtr before the first roll
    ov = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.05),), mode="overlay"))
    np.testing.assert_allclose(_nav(ov)[:a], mkt["spxtr"][:a] / S0, rtol=1e-12)
    # a 13-month (TAIL-style) put is priced off the 365 d VIX1Y pillar, not flat VIX6M past 184 d
    y = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", otm=0.25, tenor_months=13, hold_months=1),)), **kw)
    g = y.attrs["legs"][0]
    assert (g["expiry"] - a).days > 365
    assert g["unit_cost"] == pytest.approx(_quote(g, a, **rates)[2], rel=1e-12)
    assert g["unit_cost"] > 1.05 * _quote(g, a, **(rates | {"vols": vols[:4]}))[2]


def test_term_structure_is_back_filled_before_pricing():
    mkt = _panel(periods=300)
    mkt["vix"] = mkt["vix3m"] = mkt["vix6m"] = 20 + 2 * np.sin(np.arange(300) / 10)
    mkt["vix9d"] = (0.8 * mkt["vix"]).where(mkt.index > "2019-01-28")  # missing over the first leg's first days
    spec = OptionSpec((PUT25,))
    np.testing.assert_array_equal(sleeves.option_sleeve(mkt, spec)["ret"],
                                  sleeves.option_sleeve(pricing.fill_term_structure(mkt), spec)["ret"])


def test_delta_leg_strike():
    df = sleeves.option_sleeve(_panel(periods=30), OptionSpec((Leg("P", delta=0.05),)))
    g = df.attrs["legs"][0]
    T = (g["expiry"] - g["open_date"]).days / 365
    assert g["K"] == pytest.approx(pricing.strike_for_delta(S0, T, 0.2, 130.0, 0.0, 0.0, 0.05, "P"), rel=1e-12)


# z_cap 2.5: the 25% OTM put sits at z ~ 5, beyond the flat-wing cap; beta 1: the panel's SKEW 130 is off the
# anchor (gamma 3 vs GAMMA_REF 4.919), so the proportional rule flattens the wing
@pytest.mark.parametrize("kw", [{"z_cap": 2.5}, {"beta": 1.0}])
def test_smile_knob_reaches_quotes_and_delta_strikes(kw):
    mkt = _panel(periods=30)
    g = sleeves.option_sleeve(mkt, OptionSpec((PUT25,)), **kw).attrs["legs"][0]
    assert g["unit_cost"] == pytest.approx(_quote(g, g["open_date"], **kw)[2], rel=1e-12)
    assert g["unit_cost"] != pytest.approx(_quote(g, g["open_date"])[2], rel=1e-3)
    d = sleeves.option_sleeve(mkt, OptionSpec((Leg("P", delta=0.01),)), **kw).attrs["legs"][0]
    T = (d["expiry"] - d["open_date"]).days / 365
    args = (S0, T, 0.2, 130.0, 0.0, 0.0, 0.01, "P")
    assert d["K"] == pytest.approx(pricing.strike_for_delta(*args, **kw), rel=1e-12)
    assert d["K"] != pytest.approx(pricing.strike_for_delta(*args), rel=1e-4)


@pytest.mark.parametrize(
    "spec",
    [
        OptionSpec((PUT25,), premium_frac=0.0),
        OptionSpec((PUT25,), premium_frac=1.5),
        OptionSpec((PUT25,), mode="hedge"),
        OptionSpec((Leg("P"),)),  # neither otm nor delta
        OptionSpec((Leg("P", otm=0.25, delta=0.05),)),  # both
        OptionSpec(()),
        OptionSpec((Leg("X", otm=0.25),)),
        OptionSpec((Leg("P", otm=0.25, tenor_months=0),)),
        OptionSpec((PUT25,), monetize_mult=1.0),
        OptionSpec((Leg("P", otm=0.05, qty=-1.0),)),  # a premium package must cost > 0
        OptionSpec((Leg("P", otm=0.25, hold_months=2),)),  # held past its expiry
        OptionSpec((Leg("P", otm=0.05),), mode="overlay", roll_every_months=3),  # a 1-month put, quarterly rolls
        OptionSpec((Leg("P", otm=0.05, strike_rule="round"),)),
        OptionSpec((Leg("P", otm=0.05, strike_rule="floor", grid=0.0),)),
        OptionSpec((Leg("P", otm=0.05, ref="noon"),)),
        OptionSpec((PUT25,), settle="pm"),
        OptionSpec((PUT25,), buys_per_month=0),
        OptionSpec((PUT25,), buys_per_month=22),
        OptionSpec((PUT25,), buys_per_month=4),  # a budget of cash: each purchase would spend a share of what is left
        OptionSpec((PUT25,), sell_from=0.0),
        OptionSpec((PUT25,), sell_from=1.2),
        OptionSpec((PUT25,), sell_from=0.5, monetize_mult=5.0),  # two selling rules
        OptionSpec((PUT25, Leg("P", otm=0.35, qty=-0.5)), sell_from=0.5),  # would leave the sold put uncovered
        OptionSpec((PUT25, Leg("C", otm=0.10)), sell_from=0.5),
        OptionSpec((Leg("P", otm=0.0),), sell_from=0.5),  # no way to go to the strike
    ],
)
def test_invalid_spec_raises(spec):
    with pytest.raises(ValueError):
        sleeves.option_sleeve(_panel(periods=30), spec)


def test_tbill_sleeve_accrues_actual_360():
    r = sleeves.tbill_sleeve(_panel(periods=4, start="2019-01-02", rf=0.05))  # Wed, Thu, Fri, Mon
    np.testing.assert_allclose(r, [0, 0.05 / 360, 0.05 / 360, 0.05 * 3 / 360], rtol=0, atol=1e-15)


def test_bond_proxy_carry_and_repricing():
    idx = pd.bdate_range("2019-01-02", periods=4)  # Wed, Thu, Fri, Mon
    flat = sleeves.bond_proxy(pd.Series(5.0, idx))
    np.testing.assert_allclose(flat, [0, 0.05 / 365, 0.05 / 365, 0.05 * 3 / 365], rtol=0, atol=1e-12)
    jump = sleeves.bond_proxy(pd.Series([5.0, 5.0, 6.0, 6.0], idx))
    # 5% par bond, 20 semiannual periods, repriced at 6%: 2.5 (1 - 1.03^-20)/0.03 + 100/1.03^20 = 92.5613
    assert jump.iloc[2] == pytest.approx(0.925613 - 1 + 0.05 / 365, abs=1e-6)
    assert (sleeves.bond_proxy(pd.Series(0.0, idx)) == 0).all()  # zero yield: annuity factor 2M, P = 100


def test_tsmom_long_then_flat():
    idx = pd.bdate_range("2019-01-01", periods=600)  # to 2021-04-19
    tr = pd.Series(100 * np.cumprod(np.where(np.arange(600) < 300, 1.001, 0.999)), idx)  # up 300 days, then down
    rf = pd.Series(np.where(idx < "2020-10-01", 0.10, 0.0), idx)  # a step while flat exposes the one-day lag
    r = sleeves.tsmom_sleeve(tr, rf)
    # the first full 252-row lookback ends 2019-12-19, so the 2019-12-31 month end is the first signal (long).
    # With 10% T-bills the 12-month excess turns negative on 2020-06-11 (TR alone: only on 2020-08-18), so the
    # 2020-06-30 signal is flat
    long = (idx >= "2020-01-01") & (idx <= "2020-06-30")
    np.testing.assert_allclose(r[long], tr.pct_change()[long], rtol=0, atol=1e-15)
    rfd = rf.shift(1) * idx.to_series().diff().dt.days / 360
    np.testing.assert_allclose(r[~long][1:], rfd[~long][1:], rtol=0, atol=1e-15)
    assert r.iloc[0] == 0 and r["2020-10-01"] == pytest.approx(0.10 / 360, abs=1e-15) and r["2020-10-02"] == 0


def test_overlay_keeps_returns_off_the_panel_dates():
    idx = pd.bdate_range("2019-01-01", periods=300)
    mkt = pd.DataFrame({"spx": 3000.0, "spxtr": 3000.0, "vix": 15.0, "vix9d": 15.0, "vix3m": 15.0, "vix6m": 15.0,
                        "vix1y": 15.0, "skew": 115.0, "rf": 0.0, "q": 0.0}, idx)
    days = pd.date_range(idx[0], idx[-1])
    r = pd.Series(0.001, days)  # earns every calendar day, weekends included
    r.iloc[0] = 0.0
    spec = OptionSpec((Leg("P", otm=0.05, tenor_months=1, hold_months=1),), mode="overlay", coverage=1e-9)
    out = sleeves.option_sleeve(mkt, spec, underlying=r)
    assert (1 + out["ret"]).prod() == pytest.approx((1 + r).prod(), rel=1e-6)


def test_tsmom_signal_from_a_longer_history_has_no_cold_year():
    idx = pd.bdate_range("2018-01-01", periods=600)
    tr = pd.Series(100 * 1.001 ** np.arange(600), idx)  # rises every day: long from the first signal on
    rf = pd.Series(0.01, idx)
    cash = (1 + sleeves.cash_returns(rf)).cumprod()
    signal = tr / tr.shift(252) - cash / cash.shift(252)
    cut = idx[300:]
    cold = sleeves.tsmom_sleeve(tr[cut], rf[cut])
    warm = sleeves.tsmom_sleeve(tr[cut], rf[cut], excess=signal[cut])
    assert (cold.iloc[1:250] < 1e-4).all()  # T-bills for a year
    np.testing.assert_allclose(warm.iloc[1:], tr[cut].pct_change().iloc[1:], rtol=0, atol=1e-15)


def test_universa_sleeve_builds_fast():
    rng = np.random.default_rng(7)
    n = 9000
    spx = 350 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    vix = 18 * np.exp(0.3 * np.sin(np.arange(n) / 150) + rng.normal(0, 0.08, n))
    mkt = pd.DataFrame(
        {"spx": spx, "spxtr": spx * np.exp(0.02 * np.arange(n) / 252), "vix": vix, "vix9d": 0.9 * vix,
         "vix3m": 1.05 * vix, "vix6m": 1.1 * vix, "vix1y": 1.15 * vix, "skew": 115 + 20 * rng.random(n),
         "rf": 0.03, "q": 0.02},
        index=pd.bdate_range("1990-01-02", periods=n),
    )
    # weekly buys, as the preset; monetize at 1.5x, which this calm panel reaches
    spec = OptionSpec((Leg("P", otm=0.25, tenor_months=2, hold_months=1),), budget_base="anchor", monetize_mult=1.5,
                      buys_per_month=4)
    t0 = time.perf_counter()
    df = sleeves.option_sleeve(mkt, spec)
    took = time.perf_counter() - t0
    print(f"Universa-like sleeve on {n} days: {took:.2f} s, {df['event'].sum()} events")
    assert took < 5  # target < 2 s; slack for slow machines
    assert any(g["close_reason"] == "monetize" for g in df.attrs["legs"])  # some were timed too
    assert np.isfinite(df["ret"]).all() and (df["ret"] >= -1).all()
