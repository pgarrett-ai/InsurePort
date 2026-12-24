"""The safe-haven catalog: candidate presets, the shortlist, evaluation and ranking.

CANDIDATES holds the presets (Candidate; edit any parameter with dataclasses.replace), each citing
its research source in `note`. build_sleeve turns a candidate into a daily sleeve return series
(per unit of sleeve capital, the engine's convention) and its rebalance calendar; suggest shortlists
candidates from metrics.diagnose output; evaluate runs every test on one candidate (the frontier and
its empirical-Kelly w*, the drawdown-capped w_cap, the AQR deleverage twins, the block and book
bootstraps, rolling windows, crash payoffs, the calm-year bleed, the critic's stand-alone view, the
robustness re-runs) and assigns the verdict; rank orders the rows.

Sizing (addendum section 8): every candidate is judged at the same rule, its CAGR-maximizing weight
w* (best_allocation with no cap: Kelly, the single-haven rule), so a haven that cuts drawdowns enough
to meet the cap is not forced to a larger weight than one that cannot. The cap only sets w_cap, where
the AQR twins are compared. DEFERRED: the addendum's catalog comparison mode, equal-tail sizing (each
haven at the smallest w reaching a common 5th-percentile 25-year CAGR, "cannot reach target" otherwise).

Denominator discipline (addendum D13): sleeve P&L is reported in portfolio points (the hedged minus
the unhedged portfolio), never headlined as a return on premium (return_on_premium, the third
denominator, is for display next to its base). Universa / Spitznagel figures carry
UNIVERSA_LABEL (D15). The TAIL proxy and the Universa / TAIL known-answer checks live here rather than
in replicate.py: they are catalog presets read through build_sleeve and evaluate, while replicate.py
validates the pricer against Cboe's indices. Benchmarks on every evaluate row (D7): the S&P 500 TR and
60/40 over the row's sample, and the divested T-bill twin.

Pure numpy/pandas over the other modules; the only I/O is scenarios' packaged annual table.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from insureport import backtest, metrics, portfolio, pricing, replicate, scenarios, sleeves
from insureport.backtest import Policy
from insureport.portfolio import cash_returns
from insureport.sleeves import Leg, OptionSpec

ARCHETYPES = ("insurance", "alpha", "store_of_value", "baseline")
KINDS = ("option", "index", "etf", "series", "composite")
REBALANCE = ("events", "monthly", "quarterly", "annual")
H_DEFAULT = 0.04  # half-spread / mid: an 8%-of-mid spread on deep-OTM 2-3 month puts (addendum section 12)
# ponytail: the near-money overlays (prot_put, collar) share H_DEFAULT; pass pricing_kw h if their spread matters
W_UNIVERSA = 0.0333  # the 96.67 / 3.33 model portfolio
PRESET_W = {"universa_model": W_UNIVERSA, "universa_2023": 0.02, "dao_ch9": 0.005}  # each preset's own weight
# havens built from index puts (the spread and the collars also sell an option): synthetic, Cboe index or ETF
PUT_BASED = ("universa_model", "universa_2023", "dao_ch9", "put_spread", "prot_put", "collar", "pput_idx",
             "pput3m_idx", "cll_idx", "tail", "tail_proxy")
COARSE = "the smallest weight tested is too large"  # evaluate's note when w* = 0 only because smaller weights were not tried
REPLACES = "100% weight replaces the portfolio"  # w* = 1
UNIVERSA_LABEL = "self-reported, hypothetical, window-dependent"
CASH_GRID = np.linspace(0, 1, 41)  # the T-bill frontier behind the AQR twins
RELEVER_MAX_W = 1 / 3  # relever borrows w: L = 1 / (1 - w) <= 1.5, the design's "hold more equity" range
SHOCK, SHOCK_VIX = -0.20, (40.0, 55.0, 70.0)  # shock_pnl: the S&P 500 month, every VIX pillar at its end
SHOCK_SKEW = 118.0  # and SKEW: its median over the 207 days with VIX above 40, 1998-2025; it falls in crashes
CALM_ROWS = 252  # shock_pnl's pre-shock state: the medians of mkt's last year, the same recent market as its spot
FAR_DEARER = 1.1  # evaluate's far_puts_dearer check: this much more smile slope, a 30% OTM put about 40% dearer
SELL_FROM = (None, 0.25, 0.5, 0.75, 1.0)  # the selling rules the Stress lab and the case study compare (sell_rule names them)
MIN_PERIODS = 5  # fewer rebalance periods leave a block bootstrap nothing to resample: n/a
BLEED_WARN = 0.026  # calm-year bleed warning, %/yr of NAV (Brown's gross-decay estimate; addendum section 3)
TAIL_BOND, TAIL_BUDGET, TAIL_FEE = 0.90, 0.01, 0.006  # TAIL proxy: bond share of the non-put capital, puts / NAV a month, fee
# Cambria TAIL calendar-year NAV returns (data-and-implementation Q7; addendum section 4)
TAIL_CALENDAR = {2018: 0.0233, 2019: -0.1399, 2020: 0.0698, 2021: -0.1281, 2022: -0.1315, 2023: -0.1298,
                 2024: -0.0998, 2025: 0.0574}
# Universa's 96.67 / 3.33 portfolio vs the S&P 500 [universa-practice Q2; 3, 4]: (check, window start (the
# close before it), end, Universa portfolio, S&P 500, drag: the row compares the sleeve's contribution in
# portfolio points, portfolio - 0.9667 S&P 500). A window of more than a year is growth a year
UNIVERSA_CHECKS = (
    ("March 2020", "2020-02-28", "2020-03-31", 0.004, -0.124, False),
    ("Q1 2020", "2019-12-31", "2020-03-31", -0.063, -0.196, False),
    ("2019 sleeve drag (portfolio points)", "2018-12-31", "2019-12-31", -0.0169, 0.315, True),
    ("Mar-Dec 2008", "2008-02-29", "2008-12-31", 0.099, -0.307, False),
    ("Mar 2008-Mar 2020, a year", "2008-02-29", "2020-03-31", 0.115, 0.0792, False),
)
LAUNCH = {k.lower(): v for k, v in replicate.LAUNCH.items()} | {"vxth": "2011-07-29"}  # by index source
TIERS = {"cost-effective (robust)": 0, "cost-effective (fragile)": 1, "not cost-effective": 2,
         "insufficient history": 3}


@dataclass(frozen=True)
class Candidate:
    """One safe haven to test.

    archetype: the book's "insurance" | "alpha" | "store_of_value", or "baseline" (a reference row).
    kind: "option" (a synthetic SPX option sleeve from `spec`), "index" (a Cboe index level), "etf"
    (adjusted closes), "series" (T-bills, the 10-year proxy, trend) or "composite" (built from
    several). source: the panel column / px column / series the sleeve reads. w_grid: the
    allocations tried (fractions of the total portfolio; evaluate adds 0). rebalance: the portfolio
    calendar, "events" (the option sleeve's own roll dates) | "monthly" | "quarterly" | "annual".
    model_priced: option prices come from pricing.py. note: provenance and caveats for the UI.
    """

    key: str
    name: str
    archetype: str
    kind: str
    spec: OptionSpec | None = None
    source: str | None = None
    w_grid: tuple[float, ...] = ()
    rebalance: str = "events"
    model_priced: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        """Raise ValueError on an archetype, kind, rebalance or w_grid the catalog cannot run (the app edits presets)."""
        if self.archetype not in ARCHETYPES or self.kind not in KINDS or self.rebalance not in REBALANCE:
            raise ValueError(f"{self.key}: archetype {self.archetype!r}, kind {self.kind!r} or rebalance "
                             f"{self.rebalance!r} not in {ARCHETYPES}, {KINDS}, {REBALANCE}")
        if not all(0 <= w <= 1 for w in self.w_grid):
            raise ValueError(f"{self.key}: w_grid values must be in [0, 1], got {self.w_grid}")


_FINE = tuple(sorted({*np.round(np.arange(1, 25) * 0.0025, 4).tolist(), W_UNIVERSA}))  # 0.25% .. 6%, and 3.33%
_UNIT = tuple(np.round(np.arange(1, 21) * 0.05, 2).tolist())  # 5% .. 100%
# month-start tranches of the third monthly expiry (the third Friday two months on, ~11 weeks: Rule B's
# "11-12 weeks"), each sold at the second roll, 14-20 days before expiry (the first roll with <= 35 days left)
_RULE_B = {"tenor_months": 2, "hold_months": 2}
# 6% of the sleeve's year-end NAV a month = 0.20% of portfolio NAV at w = 3.33%. The year-end rebalance harvests
# the live tranches into T-bills (harvest_at_anchor), so the year's budget is cash: a base of Q4-marked puts that
# decayed before they were sold ran the fixture's sleeve dry by June 2019 and wiped it out (-100%) in July.
# ponytail: the harvest sells the December tranche a month early, so January holds one tranche, not two
# sell_from 0.5: in a crash each put is sold in fifths from half-way to its strike. Designed on US crashes (+0.6% a year over
# never selling early in 1929-2007 at model prices, +1.4% in 2008-2025 at real SPY quotes) and then run unchanged on 19
# other stock indices, 17 of them foreign: better in all 19, by 0.6% a year on average (METHODOLOGY 5.11)
UNIVERSA_SPEC = OptionSpec((Leg("P", otm=0.30, **_RULE_B),), premium_frac=0.06, budget_base="anchor",
                           roll_when="month_start", harvest_at_anchor=True, buys_per_month=4, sell_from=0.5)
# TAIL proxy: one premium sleeve whose non-put capital earns TAIL_BOND of the DGS10 bond proxy plus T-bills (the carry
# build_sleeve passes), spending TAIL_BUDGET of its NAV at every roll (anchors None), the ladder never rescaled
TAIL_SPEC = OptionSpec(
    # ponytail: the monthly expiry 14 months out stands in for TAIL's quarterly one 13-15 months out (same mean
    # tenor, monthly rather than quarterly rungs); rolls on third Fridays, so 4 months (~120 days) and 1 month left
    (Leg("P", otm=0.08, tenor_months=14, hold_months=10, qty=0.75),
     Leg("P", otm=0.08, tenor_months=14, hold_months=13, qty=0.25)),
    premium_frac=TAIL_BUDGET, budget_base="anchor",
)

CANDIDATES: dict[str, Candidate] = {c.key: c for c in (
    Candidate(
        "universa_model", "Universa model 96.67/3.33", "insurance", "option", UNIVERSA_SPEC, w_grid=_FINE,
        rebalance="annual", model_priced=True,
        # addendum section 3 / D2; universa-practice Q2-Q3; Rule B, dao-of-capital-taleb Q3.4
        note="96.67% portfolio, 3.33% in a put sleeve that keeps its spare cash in T-bills, reset at year-end. Each "
             "month it spends 6% of the sleeve (0.20% of the portfolio), in four weekly parts, on S&P 500 puts 30% out of "
             "the money with about 11 weeks to run, and sells them with two to three weeks left. In a crash it sells each "
             "put in fifths from half-way to the strike and moves the money to the portfolio. A reconstruction: Universa's "
             f"live rules are not public, and its own figures are {UNIVERSA_LABEL}.",
    ),
    Candidate(
        "universa_2023", "Universa 2023 98/2", "insurance", "option", UNIVERSA_SPEC, w_grid=(0.02,),
        rebalance="quarterly", model_priced=True,
        # universa-practice design 1; gap-7-q2 F5
        note="The Universa model's put sleeve at 2% of the portfolio, reset every quarter instead of every year, so "
             "its result does not compare with the 3.33% version. Only this weight is tested. Universa's own "
             f"figures are {UNIVERSA_LABEL}.",
    ),
    Candidate(
        "dao_ch9", "Deep OTM puts 99.5/0.5", "insurance", "option",
        # ponytail: one brentq per roll (~4 s a 1990-> build, x6 with evaluate's rebuilds); vectorise
        # strike_for_delta over the scheduled opens (sleeves' ponytail) if the app needs it faster. The book's K/S
        # 0.70 fallback is not wired: strike_for_delta brackets |delta| 0.005 at any vol and fails only on NaN
        # inputs, and rolls skip rows without usable inputs
        OptionSpec((Leg("P", delta=-0.005, tenor_months=2, hold_months=1),)),
        # fine steps first: a sleeve that spends itself every month costs 12 x w a year, so its best weight is under 0.25%
        w_grid=tuple(np.round([*np.arange(1, 5) * 0.0005, *np.arange(1, 9) * 0.0025], 4).tolist()), model_priced=True,
        # The Dao of Capital ch. 9 prototype; addendum section 3 alternatives; dao-of-capital-taleb design 5
        note="99.5% portfolio, 0.5% spent every month on 2-month S&P 500 puts very far out of the money (delta "
             "0.005, about 36% below the index), each sold a month later. No leverage. One purchase a month, so the "
             "result hangs on which day it is. Never sold early in a crash unless you set it.",
    ),
    Candidate(
        "put_spread", "Put spread 10/25", "insurance", "option",
        replace(UNIVERSA_SPEC, legs=(Leg("P", otm=0.10, **_RULE_B), Leg("P", otm=0.25, qty=-1.0, **_RULE_B)),
                sell_from=None),
        w_grid=_FINE, rebalance="annual", model_priced=True,
        # critics-and-literature design 8-9
        note="Buys S&P 500 puts 10% out of the money and sells puts 25% out of the money, on the Universa model's "
             "calendar and budget: 6% of the sleeve a month in four weekly parts, reset at year-end. Never sold early.",
    ),
    Candidate(
        "prot_put", "Protective put 5% OTM", "insurance", "option",
        OptionSpec((Leg("P", otm=0.05),), mode="overlay", buys_per_month=4), w_grid=_UNIT, model_priced=True,
        # critics-and-literature T1, T12
        note="1-month S&P 500 puts 5% out of the money, a quarter of them bought each week, held to expiry, covering the "
             "portfolio's downside beta and paid for by selling some of the portfolio. Cboe's PPUT index buys all of them "
             "on one day a month.",
    ),
    Candidate(
        "collar", "Collar 95-110", "insurance", "option",
        OptionSpec((Leg("P", otm=0.05, tenor_months=3, hold_months=3, every_months=3), Leg("C", otm=0.10, qty=-1.0)),
                   mode="overlay", buys_per_month=4),
        w_grid=_UNIT, model_priced=True,
        # addendum section 5
        note="A 3-month 95% put bought every third month and a 1-month 110% call sold every month, each in four weekly "
             "parts, covering the portfolio's downside beta. The structure of Cboe's CLL index, which trades on one day.",
    ),
    Candidate(
        "pput_idx", "Cboe PPUT index", "insurance", "index", source="pput", w_grid=_UNIT, rebalance="annual",
        # data-and-implementation Q6.1
        note="Cboe S&P 500 5% Put Protection Index: real option quotes. Back-tested before its 2015-08-03 launch.",
    ),
    Candidate(
        "pput3m_idx", "Cboe PPUT3M index", "insurance", "index", source="pput3m", w_grid=_UNIT, rebalance="annual",
        # addendum section 5; levels: data.cboe('PPUT3M') as px['pput3m']
        note="Cboe's 3-month put protection index, with puts 10% out of the money: real option quotes. Back-tested "
             "before its 2021-08-02 launch.",
    ),
    Candidate(
        "cll_idx", "Cboe CLL index", "insurance", "index", source="cll", w_grid=_UNIT, rebalance="annual",
        # from 2009-10-16 because of the file's -19.8% splice; addendum section 13
        note="Cboe S&P 500 95-110 Collar Index: real option quotes, used from 2009-10-16 because Cboe's file breaks "
             "there. Its 2020-02-28 and 2020-03-02 levels look wrong; they are kept.",
    ),
    Candidate(
        "vxth_idx", "Cboe VXTH index", "insurance", "index", source="vxth", w_grid=_UNIT, rebalance="annual",
        # a catalog candidate, not a pricer target, its w(F) schedule unverified: data-and-implementation Q6.5
        note="Cboe VIX Tail Hedge Index: the S&P 500 plus VIX calls. Back-tested before its 2011-07-29 launch.",
    ),
    Candidate(
        "tail", "Cambria TAIL ETF", "insurance", "etf", source="TAIL", w_grid=_UNIT, rebalance="annual",
        # addendum section 4
        note="Cambria Tail Risk ETF, from 2017: too short a history for a verdict. About 90% of it is 10-year "
             "Treasuries, so it also moves with interest rates.",
    ),
    Candidate(
        "tail_proxy", "TAIL proxy (filings)", "insurance", "composite", TAIL_SPEC, source="DGS10", w_grid=_UNIT,
        rebalance="annual", model_priced=True,
        # addendum section 4 / D9; gap-8-q7 F14-F15; priced off the vix1y pillar
        note="Cambria TAIL rebuilt from its filings: each month 1% of the fund buys S&P 500 puts about 8% out of "
             "the money, 14 months out, sold after 10 months (75%) and 13 months (25%). The rest is 90% 10-year "
             "Treasuries and 10% T-bills, less a 0.60% yearly fee, so it also moves with interest rates.",
    ),
    Candidate(
        "tbills", "T-bills (hold less equity)", "store_of_value", "series", source="rf", w_grid=_UNIT,
        rebalance="annual",
        # critics-and-literature design 5; FRED DTB3
        note="3-month T-bills: simply holding less equity, the baseline every hedge has to beat.",
    ),
    Candidate(
        "ust10", "10-year Treasury proxy", "store_of_value", "series", source="DGS10", w_grid=_UNIT,
        rebalance="annual",
        # par-bond proxy on FRED DGS10; addendum section 14
        note="A constant-maturity 10-year Treasury built from FRED yields, from 1962. It fell with stocks in 2022.",
    ),
    Candidate(
        "tlt", "TLT (20+ year Treasuries)", "store_of_value", "etf", source="TLT", w_grid=_UNIT, rebalance="annual",
        # addendum section 14
        note="iShares 20+ Year Treasury Bond ETF, from 2002.",
    ),
    Candidate(
        "ief", "IEF (7-10 year Treasuries)", "store_of_value", "etf", source="IEF", w_grid=_UNIT, rebalance="annual",
        # addendum section 14
        note="iShares 7-10 Year Treasury Bond ETF, from 2002.",
    ),
    Candidate(
        "gold", "Gold (GLD)", "insurance", "etf", source="GLD", w_grid=_UNIT, rebalance="annual",
        # addendum D12 (the book's index files gold under insurance)
        note="SPDR Gold Shares, from 2004. Gold's best record as a hedge is from the 1970s, before this sample.",
    ),
    Candidate(
        "trend", "S&P 500 trend (12-month TSMOM)", "alpha", "series", source="spxtr", w_grid=_UNIT,
        rebalance="annual",
        # addendum section 14
        note="Holds the S&P 500 while its past 12-month return beats T-bills and T-bills otherwise, checked every "
             "month.",
    ),
    Candidate(
        "dbmf", "DBMF (managed futures)", "alpha", "etf", source="DBMF", w_grid=_UNIT, rebalance="annual",
        # CTA replication; addendum section 14
        note="iMGP DBi Managed Futures Strategy ETF, from 2019: too short a history for a verdict.",
    ),
    Candidate(
        "sixty_forty", "60/40 reference", "baseline", "composite", source="AGG", w_grid=(0.4,), rebalance="annual",
        # addendum D7
        note="A reference, not a haven: 60% portfolio and 40% US aggregate bonds (iShares AGG from 2003, a 10-year "
             "Treasury before), reset every year. On the S&P 500 it is the classic 60/40.",
    ),
)}
OPTION_PICKS = ("universa_model", "dao_ch9", "put_spread", "pput_idx", "collar")  # suggest: downside beta >= 0.7


def rebalance_calendar(
    index: pd.DatetimeIndex, how: str, events: pd.DatetimeIndex | None = None
) -> pd.DatetimeIndex:
    """Portfolio rebalance dates: the last index date of each year ("annual"), quarter ("quarterly")
    or month ("monthly"), or `events` unchanged ("events"; empty when None: buy and hold). A trailing
    partial period (the index ends before its period's last weekday) has no rebalance date, so a
    panel ending mid-year neither rebalances nor harvests option legs (harvest_at_anchor) on its last
    row. Raises ValueError for any other `how`."""
    # ponytail: weekdays, not the exchange calendar: an index ending on a holiday-shortened period's last
    # trading day before its last weekday loses that one final rebalance
    if how == "events":
        return pd.DatetimeIndex([]) if events is None else events
    freq = {"monthly": "M", "quarterly": "Q", "annual": "Y"}.get(how)
    if freq is None:
        raise ValueError(f"rebalance must be one of {REBALANCE}, got {how!r}")
    idx = pd.DatetimeIndex(index)
    ends = idx[~idx.to_period(freq).duplicated(keep="last")]
    if len(idx) and np.datetime64(idx[-1].date()) < np.busday_offset(idx[-1].to_period(freq).end_time.date(), 0,
                                                                       roll="backward"):
        ends = ends[:-1]
    return ends


def _series(src: str, mkt: pd.DataFrame, px: pd.DataFrame | None) -> pd.Series:
    """Column `src` of the market panel, else of px; ValueError naming it when neither has a value of it."""
    for frame in (mkt, px):
        if frame is not None and src in frame and frame[src].notna().any():
            return frame[src]
    raise ValueError(f"no {src.upper()} data: its download failed, so try again in a minute")


def _anchors(c: Candidate, index: pd.DatetimeIndex) -> pd.DatetimeIndex | None:
    """Budget anchors for c's spec on index: its rebalance calendar; None (every roll is an anchor) for
    "events" candidates and the TAIL proxy (TAIL_BUDGET of its current NAV every month)."""
    return None if c.rebalance == "events" or c.kind == "composite" else rebalance_calendar(index, c.rebalance)


def _bonds(source: str, mkt: pd.DataFrame, px: pd.DataFrame | None, start: pd.Timestamp) -> pd.Series:
    """Daily returns of the bond ETF `source` (adjusted closes) from `start`, the DGS10 par-bond proxy's
    before the ETF's first price, read only when start is before it (FRED dates the ETF lacks later are left
    out: the next ETF return already holds their move). ValueError when the ETF has no price."""
    etf = _series(source, mkt, px).dropna()
    r = etf.pct_change()
    if start >= etf.index[0]:
        return r.fillna(0.0).loc[start:]  # the first return is a placeholder the engine never applies
    return r.combine_first(sleeves.bond_proxy(_series("DGS10", mkt, px)).loc[: etf.index[0]]).loc[start:]


def build_sleeve(
    c: Candidate, mkt: pd.DataFrame, px: pd.DataFrame | None, core_r: pd.Series, beta_down: float, *,
    pricing_kw: dict | None = None, chain: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.DatetimeIndex]:
    """The candidate's daily sleeve returns (per unit of sleeve capital) and its rebalance calendar.

    Everything is cut to the core's span (core_r's first to last date). mkt is the market panel
    (data.load_market); px holds the other sources by column: ETF adjusted closes (TAIL, TLT, IEF, GLD,
    DBMF, AGG), Cboe levels missing from the panel (pput3m), FRED DGS10 yields in percent.
    - option, and the composite with a spec (tail_proxy): sleeves.option_sleeve on the panel (term
      structure filled on the whole panel first) from the core's first date, h = H_DEFAULT unless
      pricing_kw (m, nu, h, z_cap, offset_bdays, passed on) says otherwise, chain passed on, anchors
      _anchors (the rebalance calendar; None for "events" and the composite); slices (sell_from) buy the core, overlay
      specs hold it (underlying core_r) and options on coverage = beta_down (ValueError unless > 0). The composite's
      cash earns TAIL_BOND x the par-bond proxy on its source's yields (DGS10, carried onto the panel's
      dates) + the rest T-bills (option_sleeve's carry), less TAIL_FEE accrued on calendar days / 365. The
      returned series carries attrs premium_paid, coverage and fallback_quotes (the sleeve's columns, daily;
      strip them before arithmetic).
      Calendar: rebalance_calendar on the panel, with the sleeve's event dates for "events".
    - index: the level's pct change (first row 0), from replicate.SPLICES' date for CLL.
    - etf: adjusted-close pct change (first row 0) on the ETF's own dates.
    - series: source "rf" T-bills, "spxtr" 12-month TSMOM (both on the whole panel, then cut), else a
      yield in percent through sleeves.bond_proxy.
    - composite without a spec (sixty_forty): px[source] returns, the DGS10 proxy's before the ETF's start
      (DGS10 needed only when the core starts before it).
    Calendar for every other kind: rebalance_calendar on the panel (empty for "events").
    """
    first, last = core_r.index[0], core_r.index[-1]
    kw = {"h": H_DEFAULT} | (pricing_kw or {})
    if c.spec is not None and "ts_filled" not in mkt:
        mkt = pricing.fill_term_structure(mkt)
    span = mkt.loc[first:last]
    if c.spec is not None:
        overlay = c.spec.mode == "overlay"
        spec = replace(c.spec, coverage=beta_down) if overlay else c.spec
        carry = None
        if c.kind == "composite":
            y = _series(c.source, mkt, px).dropna().reindex(span.index, method="ffill")
            carry = TAIL_BOND * sleeves.bond_proxy(y) + (1 - TAIL_BOND) * sleeves.tbill_sleeve(span)
        df = sleeves.option_sleeve(span, spec, underlying=core_r if overlay or spec.sell_from else None, chain=chain,
                                   anchors=_anchors(c, span.index), carry=carry, **kw)
        df.attrs = {}  # the leg ledger: nothing below reads it, and pandas deep-copies it into every derived object
        r = df["ret"].copy()
        r.attrs = {}
        if carry is not None:
            r -= TAIL_FEE * span.index.to_series().diff().dt.days.fillna(0) / 365
        r.attrs = {k: df[k] for k in ("premium_paid", "coverage", "fallback_quotes")}
        return r, rebalance_calendar(span.index, c.rebalance, span.index[df["event"].to_numpy()])
    if c.kind in ("index", "etf"):  # a level: its first return (NaN) is the 0 placeholder
        lvl = _series(c.source, mkt, px).dropna()
        r = lvl.loc[replicate.SPLICES.get(c.source.upper()) :].pct_change().fillna(0.0)
    elif c.source == "rf":
        r = sleeves.tbill_sleeve(mkt)
    elif c.source == "spxtr":
        r = sleeves.tsmom_sleeve(mkt["spxtr"], mkt["rf"], excess=mkt.get("mom12"))
    elif c.kind == "series":
        r = sleeves.bond_proxy(_series(c.source, mkt, px))
    else:
        r = _bonds(c.source, mkt, px, first)
    return r.loc[first:last], rebalance_calendar(span.index, c.rebalance)


def suggest(diag: dict) -> list[tuple[str, str]]:
    """Shortlist (candidate key, reason) from metrics.diagnose output (downside_beta, eff_n, top1), in
    priority order, each key once with its reasons joined by ". ": tbills (the baseline); downside beta
    >= 0.7 the index-put presets OPTION_PICKS; downside beta < 0.4 trend and ust10, the alternatives
    without index beta; then always ust10 (2022 shown), gold, trend, tail and dbmf (short history) and
    tail_proxy (TAIL's structure with a longer history). Every index-put key suggested (OPTION_PICKS,
    tail, tail_proxy) gets the basis-risk warning when downside beta < 0.4 and "index puts hedge beta,
    not single-name risk" when eff_n < 5 or top1 > 0.25, unless the optional r2 (the squared correlation with
    the S&P 500) is 0.9 or more: a book of one index fund is one holding but no single name."""
    b, eff_n, top1, r2 = (diag.get(k, np.nan) for k in ("downside_beta", "eff_n", "top1", "r2"))
    out = [("tbills", "Baseline to beat: less equity")]
    if b >= 0.7:
        out += [(k, f"Downside beta {b:.2f}: index puts fit") for k in OPTION_PICKS]
    risk = f"Downside beta {b:.2f}: index puts carry basis risk"
    if b < 0.4:
        out += [("trend", f"{risk}, trend does not"),
                ("ust10", f"{risk}, Treasuries do not")]
    out += [
        ("ust10", "Often up in a crash, down with stocks in 2022"),
        ("gold", "Up in some crashes, no contract behind it"),
        ("trend", "Leaves stocks when their 12-month trend turns down"),
        ("tail", "Tail-hedge fund from 2017: too short a history"),
        ("dbmf", "Managed futures fund from 2019: too short a history"),
        ("tail_proxy", "TAIL rebuilt from its filings, longer history"),
    ]
    puts = [k for k in (*OPTION_PICKS, "tail", "tail_proxy") if k in {k for k, _ in out}]
    if b < 0.4:
        out += [(k, risk) for k in puts]
    if (eff_n < 5 or top1 > 0.25) and not r2 >= 0.9:
        conc = f"Index puts miss single-name risk (top holding {top1:.0%})"
        out += [(k, conc) for k in puts]
    reasons: dict[str, list[str]] = {}
    for k, why in out:
        reasons.setdefault(k, []).append(why)
    return [(k, ". ".join(v)) for k, v in reasons.items()]


def funded_frontier(
    core_r: pd.Series, sleeve_r: pd.Series, grid: np.ndarray, rebalance: pd.DatetimeIndex, policy: Policy,
    funding: str, rf: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The frontier table and NAV frame over the grid under a funding mode, as evaluate runs it: "carve_out" is
    backtest.frontier ((1 - w) core + w sleeve; crash windows metrics.CRASHES, read at call time); "relever" keeps
    100% in the core at every rebalance and buys the sleeve with a loan of w at rf + 50 bp (portfolio.loan_returns)."""
    loan = None if funding == "carve_out" else portfolio.loan_returns(core_r.index, rf)
    return backtest.frontier(core_r, sleeve_r, grid, rebalance, policy, metrics.CRASHES, loan)


def _sleeve_share(nav_w: pd.Series, sleeve_r: pd.Series, rebalance: pd.DatetimeIndex, w: float) -> pd.Series:
    """The sleeve's share of portfolio NAV at weight w on nav_w's dates: w on the first date and on
    rebalance dates (after the reset; dates off nav_w's calendar move to the next one, as in
    backtest.simulate), w nav_w[r] G / nav_w in between, G the sleeve's growth since r, the last of them."""
    # ponytail: ignores band rebalances and costs (Policy.band None, tc ~ 2 bp); exact for calendar rebalancing at tc 0
    d = nav_w.index
    g = 1 + backtest.period_returns(sleeve_r, d).iloc[:, 0].reindex(d).fillna(0.0)
    due = np.zeros(len(d), dtype=bool)
    pos = d.searchsorted(rebalance)
    due[pos[pos < len(d)]] = True
    due[0] = True
    g[due] = 1.0
    return w * nav_w.where(due).ffill() * g.groupby(due.cumsum()).cumprod() / nav_w


def calm_years(nav_w: pd.Series, nav_0: pd.Series, spx_annual: pd.Series) -> pd.Series:
    """The calendar-year return differences ret_w - ret_0 over the full calendar years
    (metrics.full_year_returns) whose S&P 500 return (spx_annual, by year) is above -15% (outside the
    crash bin; 2020, up on the year, is one of them)."""
    a = metrics.full_year_returns(pd.concat([nav_w, nav_0], axis=1, keys=["w", "u"]).dropna())
    calm = spx_annual.reindex(a.index) > scenarios.REGIME_EDGES[1]
    return (a["w"] - a["u"])[calm.to_numpy()]


def calm_year_bleed(nav_w: pd.Series, nav_0: pd.Series, spx_annual: pd.Series) -> float:
    """Mean of calm_years: negative = the hedge's cost when no crash comes, in portfolio points. NaN without one."""
    return float(calm_years(nav_w, nav_0, spx_annual).mean())


def critic_view(sleeve_r: pd.Series, spxtr_r: pd.Series, rf: pd.Series) -> dict:
    """The sleeve stand-alone, the critics' (AQR's) view: cagr and max_dd of its NAV, ann_vol, sharpe
    (mean / std of the daily excess return over cash_returns(rf) x sqrt 252) and the daily OLS of its
    excess return on the S&P 500's (spxtr_r) on common dates: beta and alpha (intercept x 252), both NaN for a
    sleeve that loses over 99% a year on its own: its daily returns are on what little is left, and 252 of them
    add up to thousands of percent nobody earned. The first row is the placeholder every sleeve starts with and
    is skipped."""
    s = sleeve_r.copy()
    s.attrs = {}
    nav = metrics.nav_from_returns(s)
    cash = cash_returns(rf.reindex(s.index).ffill())
    ex = (s - cash).iloc[1:]
    both = pd.concat([ex, spxtr_r.reindex(ex.index) - cash.iloc[1:]], axis=1).dropna()
    y, x = both.iloc[:, 0], both.iloc[:, 1]
    cagr = float(metrics.cagr(nav))
    beta = metrics.beta(y, x) if cagr > -0.99 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):  # a T-bill sleeve has no excess return: NaN Sharpe
        sharpe = float(ex.mean() / ex.std() * np.sqrt(252))
    return {
        "cagr": cagr,
        "ann_vol": float(metrics.ann_vol(s.iloc[1:])),
        "max_dd": float(metrics.max_drawdown(nav)),
        "sharpe": sharpe,
        "alpha": float((y.mean() - beta * x.mean()) * 252),
        "beta": beta,
    }


def return_on_premium(sleeve_r: pd.Series, rf: pd.Series, rebalance: pd.DatetimeIndex) -> float:
    """A premium-mode option sleeve's net option P&L per dollar of premium, the third denominator (D13: shown next
    to its base, never as the headline), with the sleeve refilled to unit capital at each portfolio rebalance as
    the engine refills it. Per period between rebalance dates (rows grouped as backtest.period_returns groups
    them; the placeholder first row's return skipped, its purchase kept): P&L = the sleeve's growth over the period
    minus T-bills' (cash_returns of rf carried onto its dates), premium = build_sleeve's premium_paid attrs (a
    fraction of the NAV at the time) x the sleeve's growth since the period start, except on a period's last row (a
    rebalance date), whose purchase is made with the refilled unit capital of the next period (x 1, after a
    wipe-out too); the result is the summed P&L over the summed premium. -1 = every premium dollar lost, 0 =
    break-even. NaN without premium_paid attrs or premium spent, and when a rebalance falls between purchases while
    options are held (the coverage attr): that refill buys options at their mark, which premium_paid does not count.
    Not for overlays: their excess return includes the core they hold."""
    paid, held = sleeve_r.attrs.get("premium_paid"), sleeve_r.attrs.get("coverage")
    if paid is None or not paid.sum() > 0:
        return np.nan
    if held is not None and ((held > 0) & ~(paid > 0))[held.index.isin(rebalance)].any():
        return np.nan
    s = sleeve_r.copy()
    s.attrs = {}
    s.iloc[0] = 0.0  # the placeholder: NAV 1 on the first row, which can still buy (month-start rolls)
    cash = cash_returns(rf.reindex(s.index).ffill())
    period = pd.DatetimeIndex(rebalance).sort_values().searchsorted(s.index)
    end = np.r_[period[1:] != period[:-1], False]  # a period's last row: the engine refills the sleeve after it
    growth = (1 + s).groupby(period).cumprod()  # the sleeve's NAV per unit of period-start capital
    pnl = growth.groupby(period).last() - (1 + cash).groupby(period).prod()
    spent = paid.reindex(s.index).fillna(0.0) * np.where(end, 1.0, growth)
    return float(pnl.sum() / spent.sum())


def shock_pnl(
    c: Candidate, mkt: pd.DataFrame, w: float, *, equity: float | None = None, pricing_kw: dict | None = None,
) -> dict[float, float]:
    """P&L of an S&P 500 portfolio over a one-month fall of SHOCK (-20%) for a put preset (any candidate with a
    spec) at weight w, by the VIX level reached (SHOCK_VIX): equity x SHOCK + w x the sleeve's return from
    one roll to the next, equity the S&P 500 weight (1 - w by default, the carve-out; 1 under relever
    funding). The addendum (section 3) asks for this next to every put preset.

    The sleeve is the candidate's spec on a synthetic panel of 300 business days from 2001-03-01: S at
    mkt's last S&P 500 close, every VIX pillar, SKEW, rf and q at their medians over mkt's last CALM_ROWS
    rows (today's calm market, as S is: a whole-history median mixes 1990s SKEW, near 120, with today's
    spot, and SKEW moves the far puts' price, hence the notional the budget buys);
    between its last two rolls (March / April 2002 for month-start rolls: a steady-state ladder by then,
    clear of the year-end anchor's harvest; anchors as build_sleeve sets them, less any inside the shock) S falls
    geometrically to (1 + SHOCK) S, every pillar moves linearly to the SHOCK_VIX value and SKEW to SHOCK_SKEW, which
    prices 10-15% OTM puts within 3 vol points of the quotes of real crashes. An overlay
    holds that index (its spec's coverage); the TAIL proxy's cash earns T-bills. Pricing as build_sleeve
    (h = H_DEFAULT unless pricing_kw). Raises ValueError when c has no spec.
    """
    # ponytail: a flat post-shock term structure (real crashes invert it), the TAIL proxy's Treasury held flat through
    # the shock and its fee left out
    if c.spec is None:
        raise ValueError(f"{c.key}: shock_pnl needs an option spec")
    idx = pd.bdate_range("2001-03-01", periods=300)
    rolls = sleeves.roll_dates(idx, c.spec.roll_every_months, (pricing_kw or {}).get("offset_bdays", 0), c.spec.roll_when)
    i0, i1 = idx.get_indexer(rolls[-2:])
    vols = sleeves._VOLS  # ponytail: private name; renaming it touches test_replicate, outside this slice
    calm = mkt.reindex(columns=[*vols, "skew", "rf", "q"]).iloc[-CALM_ROWS:].median()
    anchors = _anchors(c, idx)
    if anchors is not None:  # no harvest inside the shock: where a quarter-end falls in this made-up month means nothing
        anchors = anchors[(anchors <= idx[i0]) | (anchors > idx[i1])]
    k = np.clip((np.arange(len(idx)) - i0) / (i1 - i0), 0.0, 1.0)  # 0 up to the shock's start, 1 from its end
    S = float(mkt["spx"].dropna().iloc[-1]) * (1 + SHOCK) ** k
    eq = 1 - w if equity is None else equity
    out = {}
    for v in SHOCK_VIX:
        ends = dict.fromkeys(vols, v) | {"skew": SHOCK_SKEW}
        panel = pd.DataFrame({"spx": S, "spxtr": S, "rf": calm["rf"], "q": calm["q"],
                              **{p: calm[p] + (end - calm[p]) * k for p, end in ends.items()}}, index=idx)
        df = sleeves.option_sleeve(panel, c.spec, anchors=anchors, **({"h": H_DEFAULT} | (pricing_kw or {})))
        month = (1 + df["ret"].iloc[i0 + 1 : i1 + 1]).prod() - 1  # from the roll's NAV_post (a restart's unit capital)
        out[v] = float(eq * SHOCK + w * month)
    return out


def universa_checks(nav_3_33: pd.Series, spxtr: pd.Series) -> pd.DataFrame:
    """Known-answer comparisons with Universa's reported 96.67 / 3.33 portfolio (UNIVERSA_LABEL; informational,
    never fit targets): one row per UNIVERSA_CHECKS window, columns check, universa_reported, ours (the
    window return of nav_3_33, metrics.window_return from the close before the window, a year when the window is
    longer than one; for the drag row its 2019 return minus 0.9667 x the S&P 500's, the sleeve's contribution in
    portfolio points), gap = ours - universa_reported, spx_reported, spx_ours (the same for spxtr) and label
    (UNIVERSA_LABEL, D15). NaN where the series do not cover a window."""
    rows = []
    for check, a, b, port, spx, drag in UNIVERSA_CHECKS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ours, spx_ours = metrics.window_return(nav_3_33, a, b), metrics.window_return(spxtr, a, b)
        ours -= (1 - W_UNIVERSA) * spx_ours if drag else 0.0
        if (b - a).days > 366:
            ours, spx_ours = ((1 + r) ** (365.25 / (b - a).days) - 1 for r in (ours, spx_ours))
        rows.append({"check": check, "universa_reported": port, "ours": ours, "gap": ours - port,
                     "spx_reported": spx, "spx_ours": spx_ours, "label": UNIVERSA_LABEL})
    return pd.DataFrame(rows)


def tail_checks(proxy_r: pd.Series) -> pd.DataFrame:
    """The TAIL proxy's calendar-year returns against Cambria TAIL's reported NAV returns (TAIL_CALENDAR;
    informational): columns year, tail_reported, ours, gap = ours - tail_reported; NaN for a year the
    proxy does not cover in full (metrics.full_year_returns)."""
    ours = metrics.full_year_returns(metrics.nav_from_returns(proxy_r.dropna())).reindex(list(TAIL_CALENDAR))
    return pd.DataFrame([{"year": y, "tail_reported": v, "ours": ours[y], "gap": ours[y] - v}
                         for y, v in TAIL_CALENDAR.items()])


def _ex_best_crash_year(ann: pd.DataFrame) -> bool | None:
    """Geometric dCAGR (h over u) still > 0 without the best of 2008 / 2020 for the hedge (largest h - u);
    None when neither year is in the full-year table."""
    years = [y for y in (2008, 2020) if y in ann.index]
    if not years:
        return None
    rest = ann.drop(max(years, key=lambda y: ann.at[y, "h"] - ann.at[y, "u"]))
    geo = (1 + rest).prod() ** (1 / len(rest)) - 1
    return bool(geo["h"] > geo["u"])


def _dice_beats(pair: pd.DataFrame, spx_annual: pd.Series, edge: float) -> bool | None:
    """Estimated-mode dice with the crash bin's edge at `edge` (bins edge / 0 / 15%): regime frequencies
    from all of spx_annual's years, per-regime mean full-year returns of pair's columns u and h; True when
    h compounds faster. None (n/a) when a regime with mass has no full year in the sample: its mean is
    unknown (a post-2009 sample has no year at or below -20%). Needs a full year (evaluate runs it on 10+)."""
    edges = (-np.inf, edge, 0.0, 0.15, np.inf)
    _, P, n = scenarios.regime_portfolio_returns(pair, spx_annual, edges)
    freq = scenarios.regime_table(spx_annual, edges)["freq"].to_numpy()
    if (n[freq > 0] == 0).any():
        return None
    g = scenarios.dice_growth(freq, P)
    return bool(g[1] > g[0])


def roll_offsets(spec: OptionSpec) -> tuple[int, ...]:
    """The other roll days to try, in trading days: a quarter, a half and three quarters of the gap between two purchases
    (5, 10, 15 at one a month; 1, 2, 3 at four). Empty at more than five purchases a month: no gap to move in."""
    gap = sleeves.MONTH_DAYS // spec.buys_per_month
    return tuple(gap * j // 4 for j in (1, 2, 3) if gap >= 4)


def sell_rule(sell_from: float | None) -> str:
    """An OptionSpec.sell_from in words."""
    if sell_from is None:
        return "never early"
    return "all at the strike" if sell_from == 1 else f"in fifths from {sell_from:.0%} of the way"


def _sold_before_expiry(spec: OptionSpec) -> bool:
    """True when some leg closes on a roll before its expiry (month-start rolls, or held fewer months
    than its tenor), where the roll-offset sweep moves timing only."""
    every = spec.roll_every_months
    return spec.roll_when == "month_start" or any(
        math.ceil((L.hold_months or L.tenor_months) / every) * every < L.tenor_months for L in spec.legs)


def _share(w: float) -> str:
    """A weight in a note: 0.0333 -> "3.33%"."""
    return f"{w * 100:.4g}%"


def evaluate(
    c: Candidate, core_r: pd.Series, sleeve_r: pd.Series, rebalance: pd.DatetimeIndex, mkt: pd.DataFrame, *,
    dd_cap: float = 0.30, cash_table: pd.DataFrame | None = None, policy: Policy = Policy(), funding: str = "carve_out",
    bootstrap_paths: int = 2000, seed: int = 0, px: pd.DataFrame | None = None, beta_down: float | None = None,
    pricing_kw: dict | None = None, chain: pd.DataFrame | None = None,
) -> dict:
    """Every test of one candidate, as one flat dict (rank's row).

    The frontier (backtest.frontier, crash windows metrics.CRASHES) on the grid {0} + c.w_grid, funding
    "carve_out" ((1 - w) core + w sleeve) or "relever" (100% in the core
    at every rebalance and the sleeve on top, bought with a loan of w at rf + 50 bp: funded_frontier; w <=
    RELEVER_MAX_W, larger grid weights dropped and noted, ValueError when no positive one is left; the
    row is labelled levered with gross_exposure 1 + w*). w_star = best_allocation with no cap (the
    CAGR maximum, Kelly: the one sizing rule for every candidate, addendum section 8); w_cap =
    best_allocation under dd_cap (NaN and noted when no grid weight meets it). The sample is the
    engine's common dates.
    Keys (bp = x 1e4; "u" = w 0, "h" = w*):
    - candidate, archetype, kind, model_priced, funding, sample_start, sample_end, years (calendar days
      / 365.25), n_crashes_in_sample (CRASHES windows inside the sample), w_star, w_cap, gross_exposure;
    - cagr_unhedged, cagr_star, d_cagr_bp, arith_cost_bp (d mean calendar-year return, the x axis of
      the cost-effectiveness plane), maxdd_unhedged, maxdd_star, calmar_star, worst_year_star;
    - the D7 benchmarks over the sample: bench_spxtr_cagr / _maxdd (S&P 500 TR, mkt spxtr) and
      bench_6040_cagr / _maxdd (60% S&P 500 TR / 40% AGG, the DGS10 proxy before AGG, rebalanced at
      year-end; NaN and noted unless px has AGG, and DGS10 when the sample starts before AGG);
    - the AQR twins against the T-bill frontier (cash_table, else computed on the sample over CASH_GRID,
      carve-out, same calendar and policy), at w_twin = w_cap, or w_eval when that is NaN (noted) or 0 (a
      0% sleeve is the core itself: nothing to compare): d_cagr_vs_dd_matched_cash_bp
      (backtest.dd_matched_cash_gap), dd_gap_vs_cagr_matched_cash (backtest.cagr_matched_cash_dd's
      maxdd_gap, the divested twin), beats_deleverage (the first > 0);
    - p_beat_10y: P(10-year CAGR h > u) in scenarios.bootstrap of the two NAVs' rebalance-period returns
      (rebalanced to h at each period end, as the engine is), bootstrap_paths paths, seed;
      d_cagr_p50_bp / d_cagr_nocrash_bp: median 25-year dCAGR of scenarios.book_bootstrap (joint /
      no_crash) on the full calendar-year returns of u and h; rolling10_win_rate: share of rolling
      10-year windows (backtest.rolling_excess) where h beats u; p_beat_10y and rolling10_win_rate are
      NaN at w* = 0 (nothing tested, not "never beats");
    - sleeve scores at w_scores (w*, or the smallest grid weight when w* = 0, noted), in portfolio
      points: crash_payoff_mean / _fast / _slow (mean crash-window return h - u, all / by
      metrics.CRASH_SPEED), calm_year_bleed, avg_premium_yr (sum of premium_paid x the sleeve's share of
      NAV, per year; option sleeves, from build_sleeve's attrs, else NaN), avg_coverage (mean daily long
      option notional / portfolio NAV for option sleeves: build_sleeve's daily coverage x the sleeve's
      share; else the sleeve's capital share, its notional),
      bleed_notional (calm_year_bleed / avg_coverage), attribution attr_crash_bp / attr_noncrash_bp (the
      sum of the year differences h - u in crash-bin / other years over the number of years: they add up
      to the mean difference) and d_beta (daily beta to the S&P 500, h minus u);
    - the put presets' own scores, at w_preset = W_UNIVERSA when the grid has it (the Universa presets), else
      w_scores: shock20_pnl (shock_pnl at SHOCK_VIX[1] for every candidate with a spec, equity 1 under
      relever; all three in notes; NaN otherwise) and, for premium option presets, the calm-year bleed
      in notes, warned above BLEED_WARN;
    - critic_sleeve_cagr, critic_sleeve_sharpe, critic_alpha, critic_beta: critic_view of the sleeve;
    - verdict: "insufficient history" if years < 10 or no crash window; else the base case (addendum
      section 15, D6) is d_cagr_p50 > 0 and d_cagr_bp > 0; when it passes, the robustness checks run:
      rolling10 (win rate >= 0.5; n/a with no full 10-year window), since2015 (dCAGR from 2015-01-01 > 0),
      ex_best_crash_year, crash_edge_-10% / -20% (estimated-mode dice, _dice_beats; n/a when a regime has
      no year in the sample), and for option / composite specs dCAGR > 0 again on rebuilt sleeves
      (build_sleeve with px, beta_down, pricing_kw, chain): roll_offsets (roll_offsets of the spec; only when
      legs are sold before expiry), sold_day_late (sell_lag 1; specs sold in slices only), mid_fills (h 0) and
      far_puts_dearer (m x FAR_DEARER; model-priced only). "cost-effective (robust)" when every check passes
      (n/a ones skipped), "cost-effective (fragile)" when one fails, else "not cost-effective"; robustness
      names each check's pass / fail / n/a ("not run" otherwise); notes collects the run's caveats.
    Plus _table (the frontier), _nav (its NAV frame) and _cash (the T-bill frontier table), which rank
    drops. beta_down None: the core's downside beta to the S&P 500 (only overlay rebuilds use it). Raises
    ValueError for an unknown funding, or for the TAIL proxy without its source (DGS10) in px (its rebuilds
    need it).
    """
    if funding not in ("carve_out", "relever"):
        raise ValueError(f"funding must be 'carve_out' or 'relever', got {funding!r}")
    if c.kind == "composite" and c.spec is not None:
        _series(c.source, mkt, px)  # the robustness rebuilds read it: fail before the frontier, not after
    extra = dict(sleeve_r.attrs)
    sleeve_r = sleeve_r.copy()
    sleeve_r.attrs = {}
    grid = np.array(sorted({0.0, *c.w_grid}))
    notes = []
    if funding == "relever":
        cut, grid = grid[grid > RELEVER_MAX_W], grid[grid <= RELEVER_MAX_W]
        if not (grid > 0).any():
            raise ValueError("borrowing is tested only up to a third of the portfolio, and every weight of this haven "
                             "is above that; pay for it by selling holdings")
        if len(cut):
            notes.append("bought with a loan: weights above 33% not tested (" + ", ".join(map(_share, cut)) + ")")
    table, nav = funded_frontier(core_r, sleeve_r, grid, rebalance, policy, funding, mkt["rf"])
    start, end = nav.index[0], nav.index[-1]
    years = (end - start).days / 365.25
    w_star, w_cap = backtest.best_allocation(table, None), backtest.best_allocation(table, dd_cap)
    w_cap = np.nan if w_cap is None else w_cap
    positive = table.index[table.index > 0]
    w_s = w_star if w_star > 0 or positive.empty else float(positive.min())
    if w_s != w_star:
        notes.append(f"no weight raised growth: calm-year, crash and premium figures read at {_share(w_s)}")
        # CAGR is concave in w: if a tenth of the first step gains nothing, no smaller weight gains 1 bp
        near = funded_frontier(core_r, sleeve_r, np.array([0.0, w_s / 10]), rebalance, policy, funding, mkt["rf"])[0]["cagr"]
        if (gain := (near.iloc[1] - near.iloc[0]) * 1e4) > 0.1:
            notes.append(f"{COARSE}: {_share(w_s / 10)} raises growth by {gain:.1f} bp a year")
    w_twin = w_cap if w_cap > 0 else w_eval({"candidate": c.key, "w_star": w_star, "w_scores": w_s, "_nav": nav})
    if np.isnan(w_cap):
        notes.append(f"no weight stays within the {dd_cap:.0%} drawdown cap: T-bill comparisons at {_share(w_twin)}")
    if w_star == 1:
        notes.append(REPLACES)
    if funding == "relever":
        notes.append(f"bought with a loan at T-bills + 0.5%: gross exposure {1 + w_star:.3g}x")
    if cash_table is None:
        cash_table, _ = backtest.frontier(core_r.loc[start:end], sleeves.tbill_sleeve(mkt).loc[start:end], CASH_GRID,
                                          rebalance, policy, metrics.CRASHES)
    spx_annual, spx_r = scenarios.load_sp500_annual(), mkt["spxtr"].pct_change()
    crash = [k for k in table.columns if k.startswith("crash:")]
    h, u = table.loc[w_star], table.loc[0.0]
    d_cagr = float(h["cagr"] - u["cagr"])
    dd_gap = backtest.dd_matched_cash_gap(table, cash_table, w_twin)
    spx = spx_r.loc[start:end].fillna(0.0)
    spx_nav = metrics.nav_from_returns(spx)
    bench = {"bench_spxtr_cagr": float(metrics.cagr(spx_nav)), "bench_spxtr_maxdd": float(metrics.max_drawdown(spx_nav)),
             "bench_6040_cagr": np.nan, "bench_6040_maxdd": np.nan}
    try:
        b60, _ = backtest.simulate(spx, _bonds("AGG", mkt, px, start).loc[:end], 0.4,
                                   rebalance_calendar(nav.index, "annual"), policy)
        bench |= {"bench_6040_cagr": float(metrics.cagr(b60[0.4])), "bench_6040_maxdd": float(metrics.max_drawdown(b60[0.4]))}
    except ValueError:  # no AGG (or DGS10 before it) in px, or no overlap with the sample
        notes.append("60/40 benchmark not run: no AGG prices (or 10-year Treasury yields before them)")

    pair = pd.DataFrame({"u": nav[0.0], "h": nav[w_star]})
    ann = metrics.full_year_returns(pair)
    p_beat = win10 = np.nan  # w* = 0 tests nothing: n/a, not "never beats"
    if w_star > 0:
        # a haven without rolls has no "events": yearly blocks, not the whole sample as one
        blocks = rebalance if len(rebalance) >= 2 else rebalance_calendar(nav.index, "annual")
        per = backtest.period_returns(pair.pct_change().iloc[1:], blocks)
        if len(per) >= MIN_PERIODS:
            boot = scenarios.bootstrap(per["u"], per["h"], np.array([0.0, 1.0]), max(1, round(len(per) / years)),
                                       horizons=(10,), n_paths=bootstrap_paths, seed=seed, dd_cap=dd_cap)
            p_beat = float(boot.at[(10, 1.0), "p_beat"])
        ex10 = backtest.rolling_excess(nav[[0.0, w_star]], 10)[w_star].dropna()
        win10 = float((ex10 > 0).mean()) if len(ex10) else np.nan  # 10 calendar years can be < 2520 rows

    def book(mode: str) -> float:
        """Median 25-year dCAGR (h over u) of the book bootstrap in `mode`; NaN when it has no year to draw."""
        try:
            out = scenarios.book_bootstrap(ann["u"], ann["h"], np.array([0.0, 1.0]), n_paths=bootstrap_paths, seed=seed,
                                           mode=mode)
        except ValueError:  # no full year (no year above -15% for no_crash)
            return np.nan
        return float(out.at[1.0, "d_cagr_p50"])

    d50 = book("joint")

    # sleeve scores at w_s, in portfolio points
    pair_s = pd.DataFrame({"u": nav[0.0], "h": nav[w_s]})
    payoff = table.loc[w_s, crash] - table.loc[0.0, crash]
    speed = np.array([metrics.CRASH_SPEED.get(k.removeprefix("crash:")) for k in crash], dtype=object)
    bleed = calm_year_bleed(nav[w_s], nav[0.0], spx_annual)
    share = _sleeve_share(nav[w_s], sleeve_r, rebalance, w_s)
    prem, cov = np.nan, float(share.mean())  # no option attrs: the sleeve's capital is its notional
    if "premium_paid" in extra:
        prem = float((extra["premium_paid"].reindex(nav.index).fillna(0.0) * share).sum() / years)
        cov = float((extra["coverage"].reindex(nav.index).ffill().fillna(0.0) * share).mean())
    a = metrics.full_year_returns(pair_s)
    diff = (a["h"] - a["u"])[a.index.isin(spx_annual.index)]
    in_crash = (spx_annual.reindex(diff.index) <= scenarios.REGIME_EDGES[1]).to_numpy()
    w_p = W_UNIVERSA if W_UNIVERSA in table.index else w_s  # BLEED_WARN and the addendum's shock are at 3.33%
    shock20 = np.nan
    if c.spec is not None:
        shock = shock_pnl(c, mkt, w_p, equity=1.0 if funding == "relever" else None, pricing_kw=pricing_kw)
        shock20 = shock[SHOCK_VIX[1]]
        notes.append(f"S&P 500 down 20% in a month, {_share(w_p)} held: " + " / ".join(f"{p:+.1%}" for p in shock.values())
                     + " with VIX " + " / ".join(f"{v:g}" for v in shock))
    if c.kind == "option" and c.spec.mode == "premium":
        calm = calm_years(nav[w_p], nav[0.0], spx_annual)
        if len(calm):  # one year such as 2020 can turn the mean, so the median goes with it
            notes.append(f"years with the S&P 500 above -15%: mean change {calm.mean():+.1%}, median {calm.median():+.1%}, "
                         f"at {_share(w_p)}" + (f", above the {BLEED_WARN:.1%} warning"
                                                     if -calm.mean() > BLEED_WARN else ""))
    critic = critic_view(sleeve_r, spx_r, mkt["rf"])
    launch = LAUNCH.get(c.source) if c.kind == "index" else None
    if launch and start < pd.Timestamp(launch):
        notes.append(f"Cboe back-test levels before the {launch} launch")
    bad = [d for d in replicate.BAD_MARKS.get(str(c.source).upper(), ()) if start <= pd.Timestamp(d) <= end]
    if c.kind == "index" and bad:
        notes.append(f"likely bad Cboe marks kept: {', '.join(bad)}")

    checks: dict[str, bool | None] = {}
    if years < 10 or not crash:
        verdict = "insufficient history"
    elif d50 > 0 and d_cagr > 0:
        since = pair.loc["2015-01-01":]
        checks = {
            "rolling10": None if np.isnan(win10) else bool(win10 >= 0.5),
            "since2015": None if len(since) < 2 else bool(metrics.cagr(since["h"]) > metrics.cagr(since["u"])),
            "ex_best_crash_year": _ex_best_crash_year(ann),
            "crash_edge_-10%": _dice_beats(pair, spx_annual, -0.10),
            "crash_edge_-20%": _dice_beats(pair, spx_annual, -0.20),
        }
        if c.spec is not None:
            beta = beta_down if beta_down is not None else metrics.downside_beta(core_r.iloc[1:], spx_r)

            def rebuilt(**over: float) -> bool:
                s, cal = build_sleeve(c, mkt, px, core_r, beta, pricing_kw=(pricing_kw or {}) | over, chain=chain)
                s.attrs = {}
                t, _ = funded_frontier(core_r, s, np.array([0.0, w_star]), cal, policy, funding, mkt["rf"])
                return bool(t.at[w_star, "cagr"] > t.at[0.0, "cagr"])

            offs = roll_offsets(c.spec) if _sold_before_expiry(c.spec) else ()
            checks["roll_offsets"] = all(rebuilt(offset_bdays=k) for k in offs) if offs else None
            if checks["roll_offsets"] is None:
                notes.append("roll days not tested: its options are held to expiry"
                             if not _sold_before_expiry(c.spec) else "roll days not tested: it buys almost every day")
            if c.spec.sell_from:
                checks["sold_day_late"] = rebuilt(sell_lag=1)
            checks["mid_fills"] = rebuilt(h=0.0)
            if c.model_priced:
                checks["far_puts_dearer"] = rebuilt(m=FAR_DEARER * (pricing_kw or {}).get("m", pricing.SKEW_MULT))
        failed = [k for k, v in checks.items() if v is False]
        verdict = "cost-effective (fragile)" if failed else "cost-effective (robust)"
        if failed:
            notes.append(f"fragile: fails {', '.join(failed)}")
    else:
        verdict = "not cost-effective"

    return {
        "candidate": c.key, "archetype": c.archetype, "kind": c.kind, "model_priced": c.model_priced,
        "funding": funding, "sample_start": start, "sample_end": end, "years": years, "n_crashes_in_sample": len(crash),
        "w_star": w_star, "w_cap": w_cap, "gross_exposure": 1 + w_star if funding == "relever" else 1.0,
        "cagr_unhedged": float(u["cagr"]), "cagr_star": float(h["cagr"]), "d_cagr_bp": d_cagr * 1e4,
        "arith_cost_bp": float(h["arith_mean"] - u["arith_mean"]) * 1e4, "maxdd_unhedged": float(u["max_dd"]),
        "maxdd_star": float(h["max_dd"]), "calmar_star": float(h["calmar"]), "worst_year_star": float(h["worst_year"]),
        **bench, "d_cagr_vs_dd_matched_cash_bp": dd_gap * 1e4,
        "dd_gap_vs_cagr_matched_cash": backtest.cagr_matched_cash_dd(table, cash_table, w_twin)["maxdd_gap"],
        "w_twin": w_twin, "beats_deleverage": bool(dd_gap > 1e-9), "p_beat_10y": p_beat,
        "d_cagr_p50_bp": d50 * 1e4, "d_cagr_nocrash_bp": book("no_crash") * 1e4, "rolling10_win_rate": win10,
        "w_scores": w_s, "crash_payoff_mean": float(payoff.mean()) if crash else np.nan,
        "crash_payoff_fast": float(payoff[speed == "fast"].mean()) if (speed == "fast").any() else np.nan,
        "crash_payoff_slow": float(payoff[speed == "slow"].mean()) if (speed == "slow").any() else np.nan,
        "calm_year_bleed": bleed, "avg_premium_yr": prem, "avg_coverage": cov,
        "bleed_notional": bleed / cov if cov > 0 else np.nan,
        "attr_crash_bp": float(diff[in_crash].sum() / len(diff)) * 1e4 if len(diff) else np.nan,
        "attr_noncrash_bp": float(diff[~in_crash].sum() / len(diff)) * 1e4 if len(diff) else np.nan,
        "d_beta": metrics.beta(nav[w_s].pct_change(), spx_r) - metrics.beta(nav[0.0].pct_change(), spx_r),
        "shock20_pnl": shock20,
        "critic_sleeve_cagr": critic["cagr"], "critic_sleeve_sharpe": critic["sharpe"], "critic_alpha": critic["alpha"],
        "critic_beta": critic["beta"], "verdict": verdict,
        "robustness": ", ".join(f"{k} {'n/a' if v is None else 'pass' if v else 'fail'}" for k, v in checks.items())
        or "not run",
        "notes": "; ".join(notes), "_table": table, "_nav": nav, "_cash": cash_table,
    }


def w_eval(row: dict) -> float:
    """The weight to read a candidate's cost at: w* when positive, else the preset's own weight (PRESET_W) when it
    is on the frontier grid, else evaluate's w_scores (the smallest grid weight). At w* = 0 every
    hedged-minus-unhedged statistic is 0 by construction, which hides what a rejected haven costs."""
    if row["w_star"] > 0:
        return row["w_star"]
    w = PRESET_W.get(row["candidate"])
    return w if w is not None and w in row["_nav"] else row["w_scores"]


def ce_point(row: dict) -> dict:
    """An evaluate row's point on the cost-effectiveness plane at w_eval: arith_cost_bp (change in the mean
    calendar-year return), vol_tax_saved_bp and d_cagr_bp (dCAGR ~ cost + tax saved; partial first and last years
    make the two sides differ a little)."""
    w, t = w_eval(row), row["_table"]
    return {"w_eval": w, "arith_cost_bp": float(t.at[w, "arith_mean"] - t.at[0.0, "arith_mean"]) * 1e4,
            "vol_tax_saved_bp": float(t.at[0.0, "vol_tax"] - t.at[w, "vol_tax"]) * 1e4,
            "d_cagr_bp": float(t.at[w, "cagr"] - t.at[0.0, "cagr"]) * 1e4}


def rank(rows: list[dict]) -> pd.DataFrame:
    """evaluate rows as a table without the "_" keys, best first: by verdict tier (TIERS: robust, fragile,
    not cost-effective, insufficient history), then d_cagr_bp descending; empty for no rows."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    order = df.assign(tier=df["verdict"].map(TIERS)).sort_values(["tier", "d_cagr_bp"], ascending=[True, False],
                                                                  kind="stable")
    return df.loc[order.index].reset_index(drop=True)
