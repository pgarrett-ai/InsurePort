"""Test the rule that sells the puts in fifths on the way to their strike on crashes it was not designed on (network
required).

Usage, from the repo root: .venv/Scripts/python scripts/selling_rules.py
The universa_model preset at 3.33% under RULES (never early, the preset's fifths, all at the strike, the fifths a trading
day late), on the S&P 500 from 1929 and on 19 other stock indices, 17 of them foreign, each a portfolio holding that index
and puts on it. The rule was designed on the S&P 500; the others had no part in it. Prints one row per market and writes
figures/selling_rules.md. Takes about half a minute on four cores.

These are model prices, also for the past. Only the S&P 500 since 1986 is priced off a real volatility index (the VIX, and
the VXO before 1990). Before that, and on all 19 others even where a local volatility index exists, the VIX is estimated
from the index's own moves (vol_model, fitted on the S&P 500 of 1986-2007 only), the longer tenors follow from it as the
S&P 500's do, and SKEW is its median of 1990-2007. What this tests is the selling rule, on falls and rebounds it has not
seen, not what puts cost in 1931 or in Mumbai.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from insureport import catalog, data, metrics, pricing
from insureport.backtest import Policy

FIGURES = Path(__file__).resolve().parents[1] / "figures"
END = "2025-12-31"  # the last full year
HEDGE, W = catalog.CANDIDATES["universa_model"], catalog.W_UNIVERSA
RULES = {"never early": (None, 0), "in fifths": (HEDGE.spec.sell_from, 0), "all at the strike": (1.0, 0),
         "in fifths, a day late": (HEDGE.spec.sell_from, 1)}  # (sell_from, sell_lag)
PILLARS = ("vix9d", "vix3m", "vix6m", "vix1y")
FIT = slice("1986-01-02", "2007-12-31")
KNOT = np.log(0.50)  # above a volatility of 50 the fit gets a slope of its own, or 1987's estimate runs away
BIG = (1987, 2008, 2020)  # the years with the fastest crashes
MARKETS = {"^N225": "Japan", "^HSI": "Hong Kong", "^GDAXI": "Germany", "^FTSE": "United Kingdom", "^FCHI": "France",
           "^KS11": "South Korea", "^AXJO": "Australia", "^GSPTSE": "Canada", "^SSMI": "Switzerland", "^AEX": "Netherlands",
           "^BVSP": "Brazil", "^BSESN": "India", "^TWII": "Taiwan", "^STI": "Singapore", "^IXIC": "Nasdaq Composite",
           "^RUT": "Russell 2000", "^IBEX": "Spain", "^MXX": "Mexico", "000001.SS": "Shanghai"}
DIVIDENDS_IN = ("^GDAXI", "^BVSP")  # total return indices: their level already holds the dividends


def closes(c: pd.Series) -> pd.Series:
    """The days with a price, up to END. The last one is repeated on END when a market closes for the year before it, or
    that year would not count as a full one."""
    c = c[c > 0][:END]
    return c.reindex(c.index.union([pd.Timestamp(END)])).ffill()


def _moves(close: pd.Series) -> pd.DataFrame:
    """What the volatility is estimated from: log realized volatility over 5, 21 and 63 days, the returns of the last 5 and
    21 days, and the last day's when it is a fall."""
    r = np.log(close).diff()
    vols = {n: np.log(np.sqrt(252 * (r**2).rolling(n).mean()).clip(lower=0.03)) for n in (5, 21, 63)}
    return pd.DataFrame(vols | {"week": r.rolling(5).sum(), "month": r.rolling(21).sum(), "fall": r.clip(upper=0), "c": 1.0})


def vol_model(close: pd.Series, vix: pd.Series) -> Callable[[pd.Series], pd.Series]:
    """close -> an estimated VIX, by least squares of ln VIX on _moves over FIT, then on that estimate with a kink at KNOT."""
    y = np.log(vix / 100).loc[FIT].dropna()
    X = _moves(close).reindex(y.index).dropna()
    y = y[X.index]
    b = np.linalg.lstsq(X, y, rcond=None)[0]

    def kinked(p: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(p)), p, np.maximum(p - KNOT, 0)]

    g = np.linalg.lstsq(kinked(X.to_numpy() @ b), y, rcond=None)[0]
    return lambda c: pd.Series(100 * np.exp(kinked(_moves(c).to_numpy() @ b) @ g), c.index)


def panel(close: pd.Series, vix: pd.Series, *, curve: pd.DataFrame, q: float | pd.Series = 0.025,
          skew: float | pd.Series = 116.0, rf: float | pd.Series = 0.03) -> pd.DataFrame:
    """The market panel sleeves.option_sleeve reads, for any index: total returns from the dividend yield q, the longer
    tenors from the VIX on `curve`'s straight lines in logs (vix and PILLARS), the level scaled to a low of 3,000 points
    (the smallest option spread is in points), days without a VIX dropped."""
    days = np.r_[0, np.diff(close.index.to_numpy()).astype("timedelta64[D]").astype(float)]
    p = pd.DataFrame({"spx": close * 3000 / close.min(), "vix": vix, "skew": skew, "q": q, "rf": rf})
    p["spxtr"] = 100 * (1 + close.pct_change().fillna(0) + p["q"] * days / 365).cumprod()
    lines = {k: np.polyfit(np.log(curve["vix"]), np.log(curve[k]), 1) for k in PILLARS}
    return p.assign(**{k: np.exp(np.polyval(line, np.log(vix))) for k, line in lines.items()}).dropna(subset=["vix"])


def yearly(mkt: pd.DataFrame, sell_from: float | None, lag: int) -> pd.DataFrame:
    """Log growth in each full calendar year of the index alone (column 0.0) and with the hedge (column W)."""
    core = mkt["spxtr"].pct_change().dropna()
    ruled = replace(HEDGE, spec=replace(HEDGE.spec, sell_from=sell_from))
    s, cal = catalog.build_sleeve(ruled, mkt, None, core, 1.0, pricing_kw={"sell_lag": lag})
    s.attrs = {}
    _, nav = catalog.funded_frontier(core, s, np.array([0.0, W]), cal, Policy(), "carve_out", mkt["rf"])
    return np.log1p(metrics.full_year_returns(nav))


def score(name: str, mkt: pd.DataFrame, first: int = 0, last: int = 9999) -> dict:
    """One row: per rule the change in growth over the index alone (bp a year, calendar years first to last), and how much
    the fifths gain over never selling early, in all, to 2007, since 2008 and without the years BIG."""
    years = {k: yearly(mkt, *rule).loc[first:last] for k, rule in RULES.items()}

    span = years["never early"].index

    def growth(k: str, keep: np.ndarray) -> float:
        y = years[k][keep].mean()
        return 1e4 * (np.exp(y[W]) - np.exp(y[0.0]))

    every = np.full(len(span), True)
    parts = {"gain": every, "gain to 2007": span <= 2007, "gain since 2008": span >= 2008,
             "without 1987, 2008, 2020": ~span.isin(BIG)}
    return {"market": name, "years": f"{span[0]}-{span[-1]}", **{k: growth(k, every) for k in RULES}} | {
        k: growth("in fifths", keep) - growth("never early", keep) for k, keep in parts.items()}


def main() -> None:
    mkt = data.load_market(end=END)
    spx = data.prices(["^GSPC"])["^GSPC"][:END]
    # the VXO, the VIX's forerunner, stands in for it in 1986-89, on the scale of their common years
    vxo, both = data.fred("VXOCLS").reindex(spx.index), slice("1990-01-02", "2007-12-31")
    fit = pd.DataFrame({"x": np.log(vxo), "y": np.log(mkt["vix"])}).loc[both].dropna()
    slope, level = np.polyfit(fit["x"], fit["y"], 1)
    vix = np.exp(level + slope * np.log(vxo["1986-01-02":"1989-12-31"])).combine_first(mkt["vix"])
    estimate = vol_model(spx, vix)
    skew = float(mkt["skew"][:"2007-12-31"].median())
    # ponytail: bills at 1% before FRED's series starts in 1954 and dividends at 4% before 1990; both sides hold the same
    rf = (data.fred("DTB3") / 100).reindex(spx.index).ffill().fillna(0.01)
    q = mkt["q"].reindex(spx.index).fillna(0.04)
    filled = pricing.fill_term_structure(mkt)
    curve = filled.loc[:"2005-12-31", ["vix", *PILLARS]]  # rows filled by regression on the VIX (pricing.fill_term_structure)
    us = panel(spx, vix.combine_first(estimate(spx)), curve=curve, q=q, skew=mkt["skew"].reindex(spx.index).fillna(skew), rf=rf)
    us.loc[filled.index, list(PILLARS)] = filled[list(PILLARS)]
    jobs = [("S&P 500, designed on it", us, 1929, 2007), ("S&P 500, partly seen", us, 2008, 9999)]
    prices = data.prices(list(MARKETS))
    for t, name in MARKETS.items():
        c = closes(prices[t])
        bills = rf.reindex(rf.index.union(c.index)).ffill().reindex(c.index)
        jobs.append((name, panel(c, estimate(c).clip(8, 130), curve=curve, skew=skew, rf=bills,
                                 q=0.0 if t in DIVIDENDS_IN else 0.025), 0, 9999))
    with ProcessPoolExecutor(4) as pool:
        t = pd.DataFrame(pool.map(score, *zip(*jobs))).set_index("market")
    other = t.iloc[2:]
    for label, some in ((f"{len(other)} other indices, average", other),
                        ("the 17 foreign ones", other.drop(["Nasdaq Composite", "Russell 2000"]))):
        t.loc[label] = {"years": "", **some.drop(columns="years").mean()}
    note = (f"In {(other['gain'] > 0).sum()} of the {len(other)} other indices the fifths beat never selling early, by "
            f"{other['gain'].mean():.0f} bp a year on average. A day late they beat it in "
            f"{(other['in fifths, a day late'] > other['never early']).sum()}, by "
            f"{(other['in fifths, a day late'] - other['never early']).mean():.0f} bp; they beat selling all at the strike "
            f"in {(other['in fifths'] > other['all at the strike']).sum()}.")
    cells = t.map(lambda v: v if isinstance(v, str) else "n/a" if np.isnan(v) else f"{v:+.0f}")
    md = [f"The universa_model preset at {W:.2%} by when its puts are sold in a crash: change in compound growth over the "
          f"index alone (bp a year, model prices, half-spread {catalog.H_DEFAULT:g}). Gain: the fifths less never early. "
          f"Written by `python scripts/selling_rules.py`.", "", note, "",
          "| market | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|",
          *(f"| {k} | " + " | ".join(r) + " |" for k, r in zip(cells.index, cells.to_numpy()))]
    print("\n".join(md))
    FIGURES.mkdir(exist_ok=True)
    (FIGURES / "selling_rules.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
