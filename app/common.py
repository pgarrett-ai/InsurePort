"""Shared plumbing for the Streamlit pages: cached loaders and engine wrappers, the settings sidebar, the page
strip and portfolio guard, the panels, the upload check. No engine math here: every number comes from insureport.

The reader decides in seconds. A page shows verdicts, numbers and flags of a few words; how a figure is worked out and
what limits it goes in an info button (help=), a tab or an expander. tests/test_app.py counts the words.

Cached wrappers take hashable arguments: primitives and tuples (an edited Candidate or a Policy travels
as dataclasses.astuple and is rebuilt inside), plus the core / sleeve return Series and rebalance dates,
which st.cache_data hashes by content (a DatetimeIndex through hash_funcs). One candidate's arguments
travel as an EvalArgs (eval_args), stored with its Evaluate result. The pages call everything through
`common.`, so tests monkeypatch market, prices_cached, pput3m and validation_cached here.
"""

import dataclasses
import io
import logging
import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.uploaded_file_manager import UploadedFile

from insureport import catalog, chains, charts, data, metrics, pricing, replicate, scenarios
from insureport.backtest import Policy
from insureport.catalog import CANDIDATES, Candidate
from insureport.portfolio import Portfolio, core_returns, parse_holdings, to_portfolio
from insureport.sleeves import Leg, OptionSpec

log = logging.getLogger(__name__)
charts.use_terminal_colours()  # before a page reads charts.STATUS

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
CASE_TABLES = ROOT / "figures" / "case_study_tables.md"
SAMPLE_NAMES = {"sp500.csv": "S&P 500 index (total return)", "voo_bnd_60_40.csv": "60/40: VOO and BND",
                "tech_concentrated.csv": "Concentrated tech: AAPL, MSFT, NVDA, AMZN, GOOGL"}
KEEP = {"persist_state": "session"}  # for every keyed widget: Streamlit otherwise drops its value on a page switch
BELOW_ALL = {  # by funding: what a haven's year below -100% means
    "carve_out": "The portfolio refilled the haven within the year and lost that money too. The figure is the "
                 "portfolio's year less what the other holdings earned, divided by the haven's weight.",
    "relever": "More than the haven's own loss. Bought with a loan, the figure also holds the portfolio that the loan "
               "keeps, less its cost, and any refill of the haven within the year."}
MIN_DAYS = 250  # a year: growth "a year" from less is an extrapolation, not a measurement
MAX_UPLOAD = 1_000_000  # bytes: the holdings CSV is a trust boundary
# build_sleeve's px: the catalog's ETF sources and the 60/40 reference's AGG
HAVEN_ETFS = tuple(sorted({c.source for c in CANDIDATES.values() if c.kind == "etf" or c.key == "sixty_forty"}))
FUNDING = {"carve_out": "selling holdings", "relever": "borrowing"}  # engine name: the page's
# the engine's verdicts in the pages' words, and their colours in markdown
VERDICT = {"cost-effective (robust)": "Pass", "cost-effective (fragile)": "Fragile", "not cost-effective": "Fail",
           "insufficient history": "Too short"}
VERDICT_COLOUR = {"Pass": "green", "Fragile": "yellow", "Fail": "red", "Too short": "gray"}
VERDICT_HELP = ("Pass: growth rises over the sample and in the median resampled 25 years. Fragile: it does, but at least one "
                "robustness check fails. Fail: it does not rise in one or both. "
                "Too short: under 10 years of history, or no crash in them.")
RULES = {"preset": "each haven's own", "events": "option roll days"}  # rebalance rules the page renames
# DEVIATION from the brief's h 0.05: catalog.H_DEFAULT (0.04, the addendum's 8%-of-mid deep-OTM spread), so the app
# matches catalog.evaluate's default
DEFAULTS = {"start": date(1990, 1, 1), "end": None, "dd_cap": 0.30, "rebalance": "preset", "band": None,
            "tc": Policy().tc_core, "funding": "carve_out", "leverage": False, "m": pricing.SKEW_MULT, "nu": 1.0,
            "h": catalog.H_DEFAULT, "offset": 0}
MODELLED = ("Black-Scholes-Merton prices on a surface built from the VIX and SKEW indices and fitted to S&P 500 ETF option "
            "quotes of 2008-2025. Puts 25-35% out of the money came out 3% below a second source's quotes over 2010-2023, "
            "but as much as 20% off in a single year. The Methodology page checks the model against three Cboe indices.")


RETRY_S = 30
_incomplete: dict[tuple, float] = {}  # (loader, arguments): when its missing data was last asked for


def _complete(load: Callable, whole: Callable[[Any], bool], *args: object) -> Any:
    """load(*args), a st.cache_data loader, except that a result that is not `whole` (a source was down) is asked
    for again after RETRY_S instead of being kept for the 6 h of a good one. Once more of it has arrived, the cached
    results computed from the partial data go too."""
    out, key, more = load(*args), (load.__name__, args), False
    if not whole(out) and time.time() - _incomplete.setdefault(key, time.time()) > RETRY_S:
        _incomplete[key] = time.time()
        load.clear(*args)
        partial, out = out, load(*args)
        more = not out.equals(partial)
    if whole(out) and _incomplete.pop(key, None) is not None or more:
        for f in (sleeve_cached, frontier_cached, evaluate_cached, validation_cached, replica_cached):
            f.clear()
    return out


def market() -> pd.DataFrame:
    """The market panel (_market), complete or retried."""
    return _complete(_market, lambda m: not any(w.endswith(": no data") for w in m.attrs["warnings"]))


def missing() -> list[str]:
    """The market panel's series that did not download (it holds them empty, and the option prices do without)."""
    return [w.removesuffix(": no data") for w in market().attrs.get("warnings", []) if w.endswith(": no data")]


def prices_cached(tickers: tuple[str, ...]) -> pd.DataFrame:
    """data.prices for these tickers (adjusted closes, one column per ticker with data), complete or retried."""
    return _complete(_prices, lambda px: set(tickers) <= set(px.columns), tickers)


def pput3m() -> pd.Series:
    """Cboe PPUT3M levels (not in the market panel), or retried."""
    return _complete(_pput3m, len)


def haven_px() -> pd.DataFrame:
    """catalog.build_sleeve's px (_haven_px), complete or retried."""
    return _complete(_haven_px, lambda px: {*HAVEN_ETFS, "DGS10", "pput3m"} <= set(px.columns))


@st.cache_data(ttl="6h", show_spinner="Loading the market panel (Yahoo Finance, Cboe, FRED)...")
def _market() -> pd.DataFrame:
    """The 1990-> market panel (data.load_market) with the VIX term structure back-filled
    (pricing.fill_term_structure). attrs: warnings, first_dates (each series' first date in this 1990-> panel,
    before any back-fill)."""
    raw = data.load_market("1990-01-01")
    mkt = pricing.fill_term_structure(raw)
    mkt.attrs["first_dates"] = {c: raw[c].first_valid_index() for c in raw}
    return mkt


@st.cache_data(ttl="6h", show_spinner="Fetching prices...")
def _prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    return data.prices(list(tickers))


@st.cache_data(ttl="6h", show_spinner=False)
def _pput3m() -> pd.Series:
    return data.cboe("PPUT3M")


@st.cache_data(ttl="6h", show_spinner="Fetching safe-haven ETFs and FRED DGS10...")
def _haven_px() -> pd.DataFrame:
    """catalog.build_sleeve's px: HAVEN_ETFS closes, FRED DGS10 (percent) and pput3m; all-NaN columns dropped, so
    a failed fetch reads as a missing source (build_sleeve's ValueError) rather than a NaN sleeve."""
    px = pd.concat([prices_cached(HAVEN_ETFS), data.fred("DGS10").rename("DGS10"), pput3m().rename("pput3m")], axis=1)
    return px.dropna(axis=1, how="all")


# ponytail: one chain in memory, keyed on the path only (a file replaced in place is not reloaded until the
# process restarts); raise max_entries if users compare chains
@st.cache_resource(show_spinner="Loading the option chain...", max_entries=1)
def chain_cached(path: str | None) -> pd.DataFrame | None:
    """chains.load_chain of a file under data/chains (spot from the panel), once per process; None = model-priced.
    A resource, not data: a multi-GB chain is neither hashed nor copied."""
    return None if path is None else chains.load_chain(path, spot=market()["spx"])


class EvalArgs(NamedTuple):
    """One candidate's evaluate_cached arguments besides the core (hashable: the sensitivity sweep's key)."""

    params: tuple  # dataclasses.astuple of the (edited) Candidate
    pricing: tuple  # (m, nu, h, offset_bdays), and sell_lag when it is not 0
    chain_path: str | None  # a file under data/chains, None = model-priced
    cover: float  # overlay coverage, x the core's value (the downside beta by default)
    dd_cap: float
    policy: tuple  # dataclasses.astuple of the Policy (band, tc on both legs)
    funding: str


def candidate_from_tuple(t: tuple) -> Candidate:
    """Inverse of dataclasses.astuple(Candidate): an edited candidate's cache-key form back to the dataclass."""
    spec = None if t[4] is None else OptionSpec(tuple(Leg(*leg) for leg in t[4][0]), *t[4][1:])
    return Candidate(*t[:4], spec, *t[5:])


def eval_args(c: Candidate, s: dict, cover: float, chain_path: str | None = None) -> EvalArgs:
    """The candidate's EvalArgs under the settings s."""
    return EvalArgs(dataclasses.astuple(c), (float(s["m"]), float(s["nu"]), float(s["h"]), int(s["offset"])),
                    chain_path, cover, s["dd_cap"],
                    dataclasses.astuple(Policy(band=s["band"], tc_core=s["tc"], tc_sleeve=s["tc"])), s["funding"])


def coverage(beta_down: float) -> float:
    """Default overlay coverage: the downside beta rounded to 0.01, inside the coverage input's [0.01, 3]."""
    return min(max(round(beta_down, 2), 0.01), 3.0)


def _pricing_kw(t: tuple) -> dict:
    return dict(zip(("m", "nu", "h", "offset_bdays", "sell_lag"), t))


@st.cache_data(show_spinner=False, max_entries=128)
def sleeve_cached(
    core_r: pd.Series, params_tuple: tuple, pricing_args: tuple, chain_path: str | None, beta_down: float
) -> tuple[pd.Series, pd.DatetimeIndex]:
    """catalog.build_sleeve of the candidate astuple'd in params_tuple on market() and haven_px(): the core
    core_r, coverage beta_down (overlays), pricing_args (EvalArgs.pricing), the chain at chain_path."""
    return catalog.build_sleeve(candidate_from_tuple(params_tuple), market(), haven_px(), core_r, beta_down,
                                pricing_kw=_pricing_kw(pricing_args), chain=chain_cached(chain_path))


@st.cache_data(show_spinner=False, max_entries=128, hash_funcs={pd.DatetimeIndex: lambda i: i.asi8.tobytes()})
def frontier_cached(
    core_r: pd.Series, sleeve_r: pd.Series, grid: tuple[float, ...], rebalance: pd.DatetimeIndex, policy_args: tuple,
    funding: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """catalog.funded_frontier: the frontier table and NAV frame over grid, carve-out or relever funding."""
    sleeve_r = sleeve_r.copy()
    sleeve_r.attrs = {}  # pandas deep-copies attrs into every derived object
    return catalog.funded_frontier(core_r, sleeve_r, np.array(grid), rebalance, Policy(*policy_args), funding,
                                   market()["rf"])


@st.cache_data(show_spinner=False, max_entries=64)
def evaluate_cached(
    core_r: pd.Series, params_tuple: tuple, pricing_args: tuple, chain_path: str | None, beta_down: float,
    dd_cap: float, policy_args: tuple, funding: str,
) -> dict:
    """catalog.evaluate of the candidate on its sleeve_cached sleeve (row keys as evaluate's, _table, _nav and
    _cash included); the arguments after core_r are an EvalArgs'."""
    sleeve, cal = sleeve_cached(core_r, params_tuple, pricing_args, chain_path, beta_down)
    if len(core_r.index.intersection(sleeve.dropna().index)) < 2:
        raise ValueError("no prices between these dates")
    row = catalog.evaluate(candidate_from_tuple(params_tuple), core_r, sleeve, cal, market(), dd_cap=dd_cap,
                           policy=Policy(*policy_args), funding=funding, px=haven_px(), beta_down=beta_down,
                           pricing_kw=_pricing_kw(pricing_args), chain=chain_cached(chain_path))
    if len(row["_nav"]) < MIN_DAYS:
        raise ValueError(f"it shares {len(row['_nav'])} trading days with the portfolio, {MIN_DAYS} needed")
    return row


@st.cache_data(show_spinner=False, max_entries=32)
def bootstrap_cached(
    rc: pd.Series, rs: pd.Series, grid: tuple[float, ...], periods_per_year: int, horizons: tuple[int, ...],
    dd_cap: float,
) -> pd.DataFrame:
    """scenarios.bootstrap (stationary blocks, 2,000 paths, seed 0) over grid and horizons."""
    return scenarios.bootstrap(rc, rs, np.array(grid), periods_per_year, horizons, dd_cap=dd_cap)


@st.cache_data(ttl="6h", show_spinner=False)  # refreshed with market()
def validation_cached(m: float, nu: float, h: float) -> pd.DataFrame:
    """replicate.validate on market() with PPUT3M: the pricer's PASS / FAIL table at these assumptions, on
    Cboe's fill convention (replicate's default: closing mid + FILL_ADD per option per roll through 2015)."""
    return replicate.validate(market(), m=m, nu=nu, h=h, pput3m=pput3m())


@st.cache_data(ttl="6h", show_spinner=False)
def replica_cached(which: str, m: float, nu: float) -> pd.Series:
    """replicate.replicate level of PPUT / PPUT3M / CLL on market() (pput3m added), on Cboe's fill convention
    (closing mid + FILL_ADD per option per roll through 2015, the mid after), h = 0."""
    return replicate.replicate(market().assign(pput3m=pput3m().reindex(market().index)), which, m=m, nu=nu)


def settings_sidebar(optional: bool = False) -> dict | None:
    """The sidebar settings, stored in st.session_state["settings"] and returned: start / end dates,
    drawdown cap, rebalance ("preset" keeps each candidate's own calendar), band, transaction cost,
    leverage toggle (off forces carve-out funding), funding, and the pricing assumptions m, nu, h and
    roll offset; then the validation banner for model-priced options. A market panel that cannot load (no network
    and no cache) stops the run with an error rather than a traceback (or returns None when the page can do without,
    `optional`); st.cache_data caches no exception, so the next run retries."""
    try:
        mkt = market()
    except RuntimeError as e:
        st.error(f"Market data unavailable ({e}): check the network, or point INSUREPORT_DATA_DIR at a filled cache.")
        if optional:
            return None
        st.stop()
    first, last = mkt.index[0].date(), mkt.index[-1].date()
    sb = st.sidebar
    if gone := missing():
        sb.warning(f"Not downloaded: {', '.join(gone).upper()}. Option prices can be off. Click anything after "
                   f"{RETRY_S} seconds to retry.")
    sb.header("Settings")
    start = sb.date_input("Start", value=max(DEFAULTS["start"], first), min_value=first, max_value=last,
                          key="set_start", **KEEP)
    end = sb.date_input("End", value=last, min_value=first, max_value=last, key="set_end", **KEEP)
    dd_cap = sb.slider("Drawdown cap (%)", 5, 60, int(DEFAULTS["dd_cap"] * 100), key="set_dd_cap", **KEEP,
                       help="The deepest drawdown you accept. It limits the \"best within cap\" weight and the "
                            "comparisons with T-bills, not the best weight itself.") / 100
    rebalance = sb.selectbox("Rebalance", ("preset", *catalog.REBALANCE), key="set_rebalance", **KEEP,
                             format_func=lambda r: RULES.get(r, r),
                             help="How often the portfolio returns to its weights. Option roll days apply only to "
                                  "havens whose options the app rolls itself.")
    band = sb.number_input("Rebalance band", 0.0, 1.0, float(DEFAULTS["band"] or 0.0), 0.05, key="set_band", **KEEP,
                           help="Also rebalance when the haven's weight drifts by this share of itself: at 0.25, a 4% "
                                "weight is reset below 3% or above 5%. 0 = calendar only.")
    tc = sb.number_input("Trading cost (bp)", 0.0, 100.0, DEFAULTS["tc"] * 1e4, 0.5, key="set_tc", **KEEP,
                         help="Paid on every trade, in basis points of its value. 100 bp = 1%.") / 1e4
    leverage = sb.toggle("Allow leverage", value=DEFAULTS["leverage"], key="set_leverage", **KEEP,
                         help="Lets you borrow to pay for a haven, at the T-bill rate plus 0.5%, and adds 1.25x and "
                              "1.5x levered lines to the growth chart on Diagnostics.")
    funding = sb.radio("Pay for a haven by", list(FUNDING), key="set_funding", **KEEP, disabled=not leverage,
                       format_func=FUNDING.get,
                       help="Selling holdings: a haven at weight w replaces w of the portfolio. Borrowing: the "
                            "portfolio stays whole and a loan of w buys the haven.")
    with sb.expander("Option pricing"):
        m = st.number_input("Skew multiplier (m)", 0.0, 3.0, float(DEFAULTS["m"]), 0.05, key="set_m", **KEEP,
                            help="Scales how much more a put costs the further it is out of the money. 0 = no wing "
                                 "premium, 1 = as S&P 500 ETF puts were quoted in 2008-2025.")
        nu = st.number_input("Volatility multiplier (nu)", 0.5, 2.0, float(DEFAULTS["nu"]), 0.05, key="set_nu", **KEEP,
                             help="Scales every implied volatility. Below 1, all options are cheaper than the VIX "
                                  "implies.")
        h = st.number_input("Half-spread (h)", 0.0, 0.5, float(DEFAULTS["h"]), 0.01, key="set_h", **KEEP,
                            help="Paid on every option trade: 0.04 buys 4% above the mid price and sells 4% below.")
        offset = st.number_input("Roll offset (business days)", 0, 20, int(DEFAULTS["offset"]), 1,
                                 key="set_offset", **KEEP,
                                 help="Trades every option roll this many business days later: a test of timing luck.")
    with st.spinner("Checking the option model..."):
        try:  # the replicas fill on Cboe's convention (mid + FILL_ADD through 2015), h = 0: h is the strategies' spread
            v = validation_cached(float(m), float(nu), 0.0)
            sb.markdown(f"Option model: {passes(v['passed'])}",
                        help="The model rebuilds three Cboe option indices, which it was not fitted to, and is compared "
                             "with the real ones: "
                             + ", ".join(f"{k} {'passes' if ok else 'fails'}" for k, ok in v["passed"].items())
                             + f". Correlation {v['corr'].min():.2f} or better; growth {v['dcagr'].min() * 100:+.1f} to "
                             f"{v['dcagr'].max() * 100:+.1f} points a year against the real index. Details on the "
                             "Methodology page.")
        except ValueError as e:
            sb.markdown("Option model: **not checked**", help=str(e))
    s = {"start": start, "end": end, "dd_cap": dd_cap, "rebalance": rebalance, "band": band or None, "tc": tc,
         "funding": funding if leverage else "carve_out", "leverage": leverage, "m": float(m), "nu": float(nu),
         "h": float(h), "offset": int(offset)}
    st.session_state["settings"] = s
    return s


def settings() -> dict:
    """The sidebar's settings, or DEFAULTS before the sidebar has run (a page run on its own)."""
    return st.session_state.get("settings", DEFAULTS)


def window(x: pd.Series) -> pd.Series:
    """x cut to the sidebar's start / end dates."""
    s = settings()
    return x.loc[pd.Timestamp(s["start"]) : None if s["end"] is None else pd.Timestamp(s["end"])]


def load_portfolio(h: pd.DataFrame, cash: float = 0.0, value: float = 1_000_000.0, proxy: bool = False) -> None:
    """Build the holdings h (parse_holdings' table) into session state (portfolio, core_r, proxied) and drop the
    previous portfolio's results. value sizes a weights portfolio; shares are valued at their last prices. Raises
    ValueError for a ticker without prices or holdings that share no date."""
    tickers = tuple(sorted(t for t in h["ticker"] if t != "CASH"))
    mkt = market()
    px = prices_cached(tickers) if tickers else pd.DataFrame()
    unknown = [t for t in tickers if t not in px.columns]
    if unknown:
        raise ValueError(f"no price data for {', '.join(unknown)}: check the ticker, or build again in a minute if the "
                         "download failed")
    px = px.loc[px.index.isin(mkt.index)]  # S&P 500 trading days: a crypto weekend compounds into Monday
    p = to_portfolio(h, px.ffill().iloc[-1] if len(px) else None, cash)
    p = p if p.value is not None else dataclasses.replace(p, value=value)
    core, proxied = core_returns(p, px, mkt["rf"], spxtr=mkt["spxtr"], proxy_fill=proxy)
    st.session_state.update(portfolio=p, core_r=core, proxied=proxied)
    for k in ("evaluated", "evaluated_on", "evaluated_args", "sensitivity"):
        st.session_state.pop(k, None)


def preload() -> None:
    """The S&P 500 sample as the session's first portfolio, so no live page opens empty. If it cannot be built (no
    prices), the pages point to the Portfolio page as they do without one."""
    if "portfolio" not in st.session_state:
        try:
            load_portfolio(parse_holdings((SAMPLES / "sp500.csv").read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            log.warning("the S&P 500 sample was not preloaded: %s", e)


def kept_editor(df: pd.DataFrame, slot: str, key: str, **kw: object) -> pd.DataFrame:
    """st.data_editor whose edits survive a page switch (it has no persist_state). session_state[slot] holds (key,
    the table this visit started from, the latest table): reopening the page starts from the latest one, another
    key from its own df. Until the first edit the latest table is df itself: the editor's identity hashes its data,
    and the copy it returns can differ in dtype, which would drop that edit."""
    kept = st.session_state.get(slot)
    if kept is not None and kept[0] == key:
        df = kept[1] if key in st.session_state else kept[2]
    edited = st.data_editor(df, key=key, **kw)
    changed = any(st.session_state[key].values())  # edited_rows, added_rows, deleted_rows
    st.session_state[slot] = (key, df, edited.reset_index(drop=True) if changed else df)
    return edited


def panel(title: str, about: str | None = None, key: str | None = None) -> DeltaGenerator:
    """A panel: content under a blue title strip, which holds the info button (`about`). terminal.css finds it by its
    key, made from `key` or the title, so a page's panels need different ones."""
    box = st.container(border=True, key=f"panel_{key or title}")
    box.header(title, anchor=False, help=about)
    return box


def table(df: Any, names: str, **kw: object) -> None:
    """st.dataframe (df: a frame of text or a formatted Styler) with a terminal's dense rows and the column `names` in
    white. No index: Streamlit draws one at 60% of the text's colour and takes no other."""
    # A Styler refuses repeated index labels, which a filtered or joined frame can have.
    styler = df.reset_index(drop=True).style if isinstance(df, pd.DataFrame) else df
    named = styler.map(lambda _: "color: #ffffff", subset=[names])
    st.dataframe(named, hide_index=True, row_height=24, placeholder="n/a", **kw)


def cards() -> DeltaGenerator:
    """A row for st.metric cards that wraps on a narrow page; st.columns would cut the numbers off."""
    return st.container(horizontal=True)


def delta(x: float, unit: str, digits: int = 0) -> dict:
    """st.metric's delta arguments for a change (basis points, or points with a digit); no arrow and no colour when it
    rounds to zero."""
    x = round(float(x), digits) + 0.0  # + 0.0: no "-0"
    return {"delta": f"{x:+.{digits}f} {unit}"} | ({"delta_color": "off", "delta_arrow": "off"} if x == 0 else {})


def rebalance_rule(c: Candidate, s: dict) -> str:
    """The candidate's rebalance rule under the sidebar's setting: its own for "preset", and for "events" (the option
    roll days) when it holds no options, which would otherwise never be rebalanced."""
    own = s["rebalance"] == "preset" or (s["rebalance"] == "events" and c.spec is None)
    return c.rebalance if own else s["rebalance"]


def signed(x: float, fmt: str = "+.2%", than: float = 0.0) -> str:
    """x as markdown, green when it is better (higher) than `than` and red when worse; plain when the gap prints as zero."""
    return f":{'green' if x > than else 'red'}[{x:{fmt}}]" if f"{x - than:{fmt}}".strip("+-0.%") else f"{x:{fmt}}"


def passes(ok: pd.Series) -> str:
    """How many of the option model's checks pass, as markdown: green when all do, red when none does."""
    return f":{'green' if ok.all() else 'yellow' if ok.any() else 'red'}[{ok.sum()} of {len(ok)} pass]"


def page_strip(title: str, about: str | None = None) -> DeltaGenerator:
    """The red strip on top of a page: its title, then what quote_line adds."""
    strip = st.container(horizontal=True, key="page_strip")
    strip.title(title, anchor=False, help=about)
    return strip


def quote_line(strip: DeltaGenerator, name: str, facts: dict[str, str], about: str | None = None) -> None:
    """What the page is looking at and its figures, label and value, on its red strip. No green or red there: neither
    reads on it."""
    with strip:
        st.markdown(f"**{name}**", help=about)
        for label, value in facts.items():
            st.markdown(f"{label} **{value}**")


def held(row: dict) -> dict:
    """What a haven did at the weight it is read at (catalog.ce_point's w_eval, so a rejected one shows its cost): that
    point with dd_change, the change in max drawdown, and crash_change, the mean change over the sample's crash windows
    (NaN without one)."""
    point, t = catalog.ce_point(row), row["_table"]
    change = t.loc[point["w_eval"]] - t.loc[0.0]
    return point | {"dd_change": float(change["max_dd"]),
                    "crash_change": float(change[[k for k in t if k.startswith("crash:")]].mean())}


def reason(row: dict) -> str:
    """A few words on why an evaluate row got its verdict; "" for a pass."""
    if row["verdict"] == "insufficient history":
        return "under 10 years" if row["years"] < 10 else "no crash in sample"
    if row["verdict"] == "not cost-effective":
        if row["w_star"] > 0:
            return "median path loses"
        return "only a smaller size gains" if catalog.COARSE in row.get("notes", "") else "every size loses"
    checks = [c for c in row["robustness"].split(", ") if not c.endswith("n/a")]
    failed = sum(c.endswith(" fail") for c in checks)
    return f"{failed} of {len(checks)} checks failed" if failed else ""


def verdict_card(col: DeltaGenerator, label: str, bp: float, verdict: str, why: str = "", about: str | None = None,
                 note: str | None = None) -> None:
    """A metric card with a haven's change in growth and, in the verdict's colour, the verdict and a few words of why.
    `note`: a few muted words on a line under them."""
    word = VERDICT[verdict]
    col.metric(label, signed(bp, "+.0f") + " bp", f"{word}: {why}" if why else word, delta_color=VERDICT_COLOUR[word],
               delta_arrow="off", delta_description=note, help=about)


def plot(fig: go.Figure, about: str | None = None, key: str | None = None) -> None:
    """A chart in a panel with the chart's title; `about`: how the chart is worked out. Names and values in it are white,
    axes grey, notes amber."""
    title = re.sub(r"([*_$~\[\]])", r"\\\1", fig.layout.title.text)
    # Plotly measures text before the web font has loaded: Lucida Console is as wide, Windows' monospace narrower
    text = {"family": "IBM Plex Mono, Lucida Console, monospace", "size": 12, "color": "#ffb000"}
    name, axis = text | {"color": "#ffffff"}, text | {"color": "#9c9c9c"}
    fig.update_layout(title=None, margin={"t": 24, "b": 40}, font=text,
                      # under the toolbar's row, clear of long tick labels; "paper" would go stale in a hidden tab
                      legend={"font": name, "x": 0, "y": 1 - 24 / (fig.layout.height or 450), "yref": "container",
                              "yanchor": "top"},
                      hoverlabel={"bgcolor": "#000000", "bordercolor": "#ffb000", "font": name},
                      modebar={"bgcolor": "#0a0a0a", "color": "#9c9c9c", "activecolor": "#ffb000"})
    fig.update_xaxes(title_font=axis, tickfont=axis)
    fig.update_yaxes(title_font=axis, tickfont=axis)
    fig.update_yaxes(tickfont=name, title=None, selector={"categoryorder": "array"})  # the havens' names need no title
    fig.update_traces(textfont=name)
    with panel(title, about, key):
        st.plotly_chart(fig, key=key)


def require_portfolio(title: str) -> tuple[Portfolio, pd.Series]:
    """The page's strip, then the loaded Portfolio and its core returns inside the sidebar's dates; st.stop() with a
    pointer to the Portfolio page when none is loaded (or the dates leave under MIN_DAYS)."""
    strip = page_strip(title)
    if "portfolio" not in st.session_state:
        st.warning("No portfolio loaded. Build one on the **Portfolio** page.")
        st.stop()
    core = window(st.session_state["core_r"])
    if (n := len(st.session_state["core_r"])) < MIN_DAYS:
        st.warning(f"Only {n} trading days shared, {MIN_DAYS} needed. On the **Portfolio** page, turn on **Fill short "
                   "histories** or drop the newest holding.")
        st.stop()
    if len(core) < MIN_DAYS:
        st.warning(f"Only {len(core)} trading days between the sidebar's dates, {MIN_DAYS} needed. Widen the dates.")
        st.stop()
    p = st.session_state["portfolio"]
    portfolio_line(strip, p, core)
    return p, core


def portfolio_line(strip: DeltaGenerator, p: Portfolio, core: pd.Series) -> None:
    """quote_line of the loaded portfolio over `core`'s dates."""
    held = sorted(p.weights.items(), key=lambda kv: -kv[1])
    nav = metrics.nav_from_returns(core)
    before = nav[nav.index.year < nav.index[-1].year]
    quote_line(
        strip, ", ".join(f"{'S&P 500 TR' if t == '^SP500TR' else t} {w:.0%}" for t, w in held[:6])
        + (f" and {len(held) - 6} more" if len(held) > 6 else ""),
        {"Last day": f"{nav.iloc[-1] / nav.iloc[-2] - 1:+.2%}",
         f"{nav.index[-1]:%Y}": f"{nav.iloc[-1] / (before.iloc[-1] if len(before) else nav.iloc[0]) - 1:+.2%}",
         "CAGR": f"{metrics.cagr(nav):+.2%}", "Max drawdown": f"{metrics.max_drawdown(nav):+.1%}",
         "Sample": f"{nav.index[0]:%Y-%m-%d} to {nav.index[-1]:%Y-%m-%d}"},
        "The loaded portfolio. Load another on the Portfolio page. CAGR: compound growth a year.")


def read_upload(f: UploadedFile) -> str:
    """Text of an uploaded holdings CSV (st.file_uploader's UploadedFile); ValueError over MAX_UPLOAD bytes
    or when it is not UTF-8 (a byte-order mark is dropped)."""
    if f.size > MAX_UPLOAD:
        raise ValueError(f"the file is {f.size:,} bytes; the limit is 1 MB")
    try:
        return f.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"not UTF-8 text ({e})") from None


def case_table(tid: str) -> pd.DataFrame:
    """One table of the committed case study (its id in figures/case_study_tables.md, e.g. "t10_scenarios"), as
    printed: "3.33%" stays text (pct reads it), "+35" is a number, "n/a" is NaN."""
    section = CASE_TABLES.read_text(encoding="utf-8").split(f"## {tid}:", 1)[1].split("\n## ", 1)[0]
    lines = [line.strip().strip("|") for line in section.splitlines() if line.startswith("|")]
    return pd.read_csv(io.StringIO("\n".join([lines[0], *lines[2:]])), sep=r"\s*\|\s*", engine="python",
                       skipinitialspace=True).rename(columns=str.strip)


def pct(x: str) -> float:
    """A printed percentage as a fraction: "-26.35%" -> -0.2635."""
    return float(x.rstrip("%")) / 100


def follow(key: str, default: object) -> None:
    """Give the widget `key` a default that moves with the portfolio and its settings: another portfolio always brings
    its own default, a changed setting only replaces a value still at the old default, so the user's own choice stays.
    Call before the widget, which takes no value."""
    owner = fingerprint(st.session_state["core_r"])[:3]  # the whole history; a market series that arrives is no new one
    owner_was, default_was = st.session_state.get(f"default:{key}", (owner, default))
    if key not in st.session_state or owner_was != owner or (
            default_was != default and st.session_state[key] == default_was):
        st.session_state[key] = default
    st.session_state[f"default:{key}"] = (owner, default)


def price_note(core: pd.Series, runs: list[EvalArgs]) -> None:
    """A caption on the option prices behind these option havens' runs: the model's or, with a chain file, on what
    share of the days its quotes priced every option held."""
    if not any(a.chain_path for a in runs):
        st.caption("Modelled option prices, not traded quotes", help=MODELLED)
        return
    share = []
    for a in runs:
        sleeve, _ = sleeve_cached(core, a.params, a.pricing, a.chain_path, a.cover)
        real = sleeve.attrs["fallback_quotes"][sleeve.attrs["coverage"] > 0] == 0  # on the days with an option held
        share.append(f"{candidate_from_tuple(a.params).name} {real.mean() if len(real) else 0:.1%}")
    st.caption(f"Real quotes from {Path(runs[0].chain_path).name}, share of days: {', '.join(share)}", help=(
        f"Days on which the file priced every option held. On the others the model priced at least one. {MODELLED}"))


def fingerprint(core: pd.Series) -> tuple:
    """The core's first and last date and a content hash, and the market series that were missing: what a stored
    result was computed on."""
    return core.index[0], core.index[-1], int(pd.util.hash_pandas_object(core).sum()), *missing()


def evaluated(core: pd.Series) -> dict:
    """The last Evaluate's results (candidate key -> {"args": EvalArgs, "row": evaluate's dict}) when they were run
    on this core and the current settings; else {} with a pointer to re-run Evaluate (a rebuilt portfolio, other
    dates or another setting since)."""
    ev = st.session_state.get("evaluated")
    if ev and st.session_state.get("evaluated_on") != (fingerprint(core), dict(settings())):
        st.info("Portfolio, settings or data changed. Run **Evaluate** again on the Candidates page.")
        return {}
    return ev or {}


def launch_note(c: Candidate, start: pd.Timestamp) -> None:
    """The "back-tested before" caption for a Cboe index candidate whose sample starts before the launch."""
    launch = catalog.LAUNCH.get(c.source) if c.kind == "index" else None
    if launch and start < pd.Timestamp(launch):
        st.caption(f"{c.name}: Cboe back-test before {launch}")
