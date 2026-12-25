"""Tests for the Streamlit app (app/) and the shared chart builders (insureport.charts): every builder
returns a titled plotly Figure with the expected traces on tiny inputs (axis titles with units, hover
text on every trace, the frontier's stacked max-DD panel instead of a second scale and its T-bill
overlay clipped to the sleeve's weights, the shaded rejection region and regime bins, the back-test
hatching); edited candidates round-trip through dataclasses.astuple (the cache keys); uploads over
1 MB or not UTF-8 are refused; the Overview opens without calling a loader, its slider moves its sentence, its put
cards show their yearly spend and its written claims hold in the case study's tables; the live pages open on the
preloaded S&P 500 sample, and choices, edited tables and an upload survive a page switch while a new portfolio brings
its own shortlist and coverage; the
Portfolio page builds a preset (weights or shares, valued at the
last prices) into session state, lists unknown tickers instead of building, keeps extra cash in its
unit across presets and proxy-fills a late ticker when asked; pages without a portfolio stop with a
pointer to the Portfolio page; Diagnostics shows its metric cards and draws the annual bars and both
means from full calendar years; Candidates evaluates a selection, with edited parameters reaching the
engine, into a ranked table with a verdict column and the return on premium of a premium sleeve, drops
it once the portfolio changes, hides per-candidate rebalance selectors the sidebar overrides and lists
only csv / zip chains; every Stress lab tab renders (the book bootstrap's three modes, roll offsets that
differ, selling rules, rolling windows that fill on a long sample), the estimated dice reads the regime table off the
backtest and keeps its editor across reruns, and the on-demand sensitivity sweep draws its tornados
(16 variants, two more with crash sales, the base among them), kept only for the sample it ran on; Methodology renders
METHODOLOGY.md or a placeholder, the validation table, the coverage table's back-fill flags, and a
warning when validation cannot run; the entry point's sidebar holds the settings and the validation
banner on its assumptions, and an unloadable market panel stops the app with an error, not a traceback.

Why: the app is the product's face; these smoke tests catch a page that raises, a missing title or
a builder that silently drops a trace. Pages run under streamlit.testing.v1.AppTest with
common.market, prices_cached, pput3m, haven_px and validation_cached monkeypatched to the 2018-2019
fixture panel and synthetic frames; no network.
"""

import ast
import base64
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from insureport import catalog, charts, metrics, portfolio, pricing, scenarios
from insureport.catalog import CANDIDATES
from insureport.portfolio import Portfolio

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))  # `streamlit run app/streamlit_app.py` puts app/ on sys.path; the pages import common
import common  # noqa: E402  (the module object the pages import, patched below)

FIXTURE = Path(__file__).parent / "fixtures" / "market_2018_2019.csv"
RAW = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
MKT = pricing.fill_term_structure(RAW)
MKT.attrs["first_dates"] = {c: RAW[c].first_valid_index() for c in RAW}
TIMEOUT = 120  # seconds per AppTest run (the default is 3)


def fake_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Synthetic adjusted closes on the fixture's dates: the S&P 500 TR path with a per-ticker drift; tickers
    starting with ZZ are unknown (no column), as data.prices drops them."""
    base = MKT["spxtr"] / MKT["spxtr"].iloc[0] * 100
    return pd.DataFrame({t: base * (1 + 0.0001 * i) ** np.arange(len(base))
                         for i, t in enumerate(tickers) if not t.startswith("ZZ")}, index=MKT.index)


HAVEN_PX = pd.concat([fake_prices(common.HAVEN_ETFS), pd.Series(2.5, MKT.index, name="DGS10"),
                      MKT["pput"].rename("pput3m")], axis=1)  # haven_px on the fixture: ETFs, a flat 2.5% DGS10, PPUT3M
VALIDATION = pd.DataFrame(
    {"window_start": pd.Timestamp("2016-01-04"), "window_end": pd.Timestamp("2019-12-31"), "te": [0.012, 0.009, 0.036],
     "dcagr": [-0.017, -0.013, -0.007], "corr": [0.98, 0.98, 0.95], "dmaxdd": 0.0, "n_months": 47,
     "te_roll": [0.05, 0.03, 0.04], "te_nonroll": [0.01, 0.008, 0.035], "passed": [False, True, False]},
    index=["PPUT", "PPUT3M", "CLL"])


@pytest.fixture
def patched(monkeypatch):
    """The app's loaders on the fixture: market panel, synthetic prices, PPUT3M and haven sources (no FRED fetch), a
    canned validation table; the unpatched caches emptied before and after, so no test reads another's results."""
    monkeypatch.setattr(common, "market", lambda: MKT)
    monkeypatch.setattr(common, "prices_cached", fake_prices)
    monkeypatch.setattr(common, "haven_px", lambda: HAVEN_PX)
    monkeypatch.setattr(common, "pput3m", lambda: MKT["pput"].rename("pput3m"))
    monkeypatch.setattr(common, "validation_cached", lambda m, nu, h: VALIDATION)
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / "views" / f"{name}.py"), default_timeout=TIMEOUT)


def _core(spy: float = 0.9) -> tuple[Portfolio, pd.Series]:
    """A SPY / cash portfolio on the fixture and its core returns."""
    p = Portfolio({"SPY": spy, "CASH": 1 - spy}, 1_000_000.0)
    return p, portfolio.core_returns(p, fake_prices(("SPY",)), MKT["rf"])[0]


def _seeded(name: str) -> AppTest:
    """A page with a 90% SPY / 10% cash portfolio already built into session state."""
    p, core = _core()
    at = _page(name)
    at.session_state["portfolio"], at.session_state["core_r"], at.session_state["proxied"] = p, core, []
    return at


def _spec(chart: Any) -> dict:
    """The plotly figure dict behind an AppTest plotly_chart element."""
    return json.loads(chart.proto.spec)


def _y(trace: dict) -> np.ndarray:
    """A trace's y values, decoding plotly's typed-array JSON."""
    y = trace["y"]
    return np.frombuffer(base64.b64decode(y["bdata"]), y["dtype"]) if isinstance(y, dict) else np.asarray(y, float)


# ---------------------------------------------------------------- charts.py

IDX = pd.bdate_range("2019-01-01", periods=10)
NAV = pd.Series([1, 1.1, 1.05, 0.9, 0.95, 1.0, 1.2, 1.15, 1.25, 1.3], IDX)
TABLE = pd.DataFrame({"cagr": [0.08, 0.085, 0.07], "max_dd": [-0.35, -0.29, -0.25]},
                     index=pd.Index([0.0, 0.05, 0.1], name="w"))
CASH = pd.DataFrame({"cagr": [0.08, 0.07, 0.05, 0.02], "max_dd": [-0.35, -0.3, -0.18, 0.0]},
                    index=pd.Index([0.0, 0.08, 0.5, 1.0], name="w"))  # a T-bill frontier on a wider grid


def _boot() -> pd.DataFrame:
    """A small block bootstrap: 10 years of monthly returns, w in {0, 0.1, 0.2}, horizons 5 and 10."""
    rng = np.random.default_rng(0)
    months = pd.date_range("2000-01-31", periods=120, freq="ME")
    return scenarios.bootstrap(pd.Series(rng.normal(0.007, 0.04, 120), months),
                               pd.Series(rng.normal(0.002, 0.01, 120), months), np.array([0.0, 0.1, 0.2]), 12,
                               horizons=(5, 10), n_paths=50)


def _figures() -> dict[str, tuple[go.Figure, int]]:
    """Every builder on tiny inputs, with the trace count it must draw."""
    years = pd.Series([0.2, -0.1, 0.05, 0.3], index=[2016, 2017, 2018, 2019])
    crashes = pd.DataFrame({"start": IDX[:2], "end": IDX[2:4], "ret": [-0.1, -0.2], "bench_ret": [-0.15, -0.3]},
                           index=["A", "B"])
    rows = pd.DataFrame({"candidate": ["tbills", "universa_model"], "arith_cost_bp": [-40.0, -10.0],
                         "d_cagr_bp": [-20.0, 15.0], "verdict": ["not cost-effective", "cost-effective (robust)"]})
    havens = pd.DataFrame({"name": ["T-bills", "Puts"], "w_eval": [0.05, 0.0333], "d_cagr_bp": [-33.0, -172.0],
                           "verdict": "not cost-effective", "put_based": [False, True]})
    gain = pd.DataFrame({"a": [-300.0, 700.0], "b": [-200.0, -90.0]}, index=pd.Index([0.0, 0.2], name="pi"))
    boot = _boot()
    w = np.linspace(0, 0.2, 5)
    p, c, h = np.array([0.1, 0.9]), np.array([-0.3, 0.1]), np.array([9.0, -1.0])
    P = scenarios.book_portfolio_returns(c, h, w)
    sweep = scenarios.crash_frequency_sweep(p, c, h, np.array([0.0, 0.05]))
    rolling = pd.DataFrame({0.0: 0.0, 0.05: np.linspace(-0.01, 0.01, 10)}, index=IDX)
    sens = pd.DataFrame({"low": [-30.0, -5.0], "high": [20.0, 4.0]}, index=["m", "h"])
    synth = pd.Series(np.linspace(100, 120, 10), IDX)
    return {
        "growth": (charts.growth_chart({"Portfolio": NAV, "S&P 500 TR": NAV * 1.01}), 2),
        "underwater": (charts.underwater_chart(NAV), 1),
        "annual": (charts.annual_bars(years, 0.1125, 0.1), 3),
        "crash": (charts.crash_table_fig(crashes), 2),
        "frontier": (charts.frontier_chart(TABLE, 0.30), 3),
        "frontier+cash": (charts.frontier_chart(TABLE, 0.30, cash_table=CASH, w_star=0.05), 6),
        "ce": (charts.ce_plane(rows), 1),
        "havens": (charts.haven_bars(havens), 2),
        "breakeven": (charts.crash_breakeven_chart(gain, 0.07, 0.1, 1928), 4),
        "payoff": (charts.payoff_scatter(years * 2, years, "Gold"), 1),
        "fan": (charts.fan_chart(boot, 10), 5),
        "dice": (charts.dice_chart(w, scenarios.dice_growth(p, P), scenarios.dice_arith(p, P), 0.05), 3),
        "crash_freq": (charts.crash_freq_chart(sweep), 2),
        "rolling": (charts.rolling_chart(rolling, 0.05, years=10), 1),
        "tornado": (charts.tornado(sens), 2),
        "replication": (charts.replication_chart(synth, synth * 1.01, "2019-01-08", "PPUT3M"), 3),
        "regime": (charts.regime_table_fig(scenarios.regime_table(scenarios.load_sp500_annual())), 1),
    }


def test_chart_builders_return_titled_figures_with_their_traces():
    for name, (fig, n) in _figures().items():
        assert isinstance(fig, go.Figure), name
        assert len(fig.data) == n, name
        assert fig.layout.title.text, name
        assert any(ax.title.text for ax in fig.select_xaxes()), name  # stacked panels title the bottom axis
        assert all(ax.title.text for ax in fig.select_yaxes()), name
        for tr in fig.data:
            assert tr.hovertemplate or tr.hoverinfo == "skip", (name, tr.name)
        colours = set()
        for tr in fig.data:
            for c in (getattr(tr.marker, "color", None), getattr(getattr(tr, "line", None), "color", None)):
                points = c if isinstance(c, (list, tuple)) else ()  # per-point colours, e.g. the annual bars'
                colours |= {c} if isinstance(c, str) else {x for x in points if isinstance(x, str)}
        assert len(colours) <= 10, name


def test_chart_units_and_shapes():
    f = _figures()
    assert f["growth"][0].layout.yaxis.type == "log"
    assert charts.growth_chart({"a": NAV}, log=False).layout.yaxis.type != "log"
    assert "%" in f["underwater"][0].layout.yaxis.title.text
    assert (np.asarray(f["underwater"][0].data[0].y) <= 0).all()
    assert [t.name for t in f["annual"][0].data[1:]] == ["arithmetic mean", "geometric (CAGR)"]
    assert "bp" in f["ce"][0].layout.xaxis.title.text and "bp" in f["ce"][0].layout.yaxis.title.text
    assert list(f["ce"][0].data[0].text) == ["tbills", "universa_model"]
    assert any(s.y1 == 0 for s in f["ce"][0].layout.shapes)  # the rejection region y <= 0
    assert sum(s.type == "rect" for s in f["payoff"][0].layout.shapes) == 4  # the four regime bins
    # points at one spot have no label, and every name on hover
    rows = pd.DataFrame({"candidate": ["a", "b", "c"], "arith_cost_bp": [0.0, 0.0, -100.0], "verdict": "x",
                         "d_cagr_bp": [0.0, 0.0, -80.0]})
    pts = charts.ce_plane(rows).data[0]
    assert list(pts.text) == ["", "", "c"] and [c[0] for c in pts.customdata] == ["a", "b", "c"]
    tight = pd.DataFrame({"candidate": ["a", "b", "c", "d"], "arith_cost_bp": [0.0, 0.0, 0.0, -100.0], "verdict": "x",
                          "d_cagr_bp": [-3.0, -4.0, 1.0, -80.0]}, index=[7, 8, 9, 10])  # a filtered table's index
    gain = charts.ce_plane(tight).data[0]
    assert list(gain.text) == ["", "b", "c", "d"]  # a haven that raises CAGR keeps its name next to a bigger loss
    near = tight.assign(arith_cost_bp=[0.0, 1.0, -50.0, -100.0], d_cagr_bp=[-40.0, -37.0, 1.0, -80.0])
    assert charts.ce_plane(near).data[0].textposition[0] == "bottom center"  # above, its name would run over b's point
    two = charts.ce_plane(rows.assign(d_cagr_bp=[20.0, 23.0, -80.0])).data[0]
    assert list(two.text) == ["a", "b", "c"] and list(two.textposition)[:2] == ["bottom center", "top center"]
    assert common.delta(-0.3, "bp") == {"delta": "+0 bp", "delta_color": "off", "delta_arrow": "off"}
    assert common.delta(-3.2, "bp") == {"delta": "-3 bp"}
    # green and red say better and worse than something: a smaller loss is green, a gap that prints as zero plain
    assert common.signed(0.012) == ":green[+1.20%]" and common.signed(-0.00001) == "-0.00%"
    assert common.signed(-0.29, "+.1%", than=-0.37) == ":green[-29.0%]"
    assert common.signed(0.098, "+.1%", than=0.109) == ":red[+9.8%]" and common.signed(0.1, "+.1%", than=0.1) == "+10.0%"
    # the bars: best on top, the weight in the label, the value at the end
    puts, other = f["havens"][0].data
    assert list(f["havens"][0].layout.yaxis.categoryarray) == ["Puts, 3.33%", "T-bills, 5%"]
    assert list(puts.text) == ["-172"] and list(other.text) == ["-33"]
    # only the line that crosses zero gets a breakeven: -300 .. 700 over 0 .. 20% crosses at 6%
    notes = [a.text for a in f["breakeven"][0].layout.annotations]
    assert notes == ["breaks even at 6%", "since 1928: 7.0%"]
    steep = pd.DataFrame({"a": [-300.0, 2000.0], "b": [-200.0, -100.0]}, index=[0.0, 0.4])
    for now in (0.0, 0.4):  # the dots stay on the axis at either end of the slider
        fig = charts.crash_breakeven_chart(steep, 0.07, now, 1928)
        lo, hi = fig.layout.yaxis.range
        assert all(lo < t.y[0] < hi for t in fig.data if t.mode == "markers")
    # max drawdown sits in its own panel under the CAGR panel, not on a second scale over it
    fr = f["frontier+cash"][0]
    assert fr.layout.yaxis2.title.text and not fr.layout.yaxis.overlaying and not fr.layout.yaxis2.overlaying
    assert {t.yaxis for t in fr.data} == {"y", "y2"}
    # the 0-100% T-bill overlay and the cap line stop at the sleeve's last weight, the overlay interpolated there
    assert max(max(t.x) for t in fr.data) == 0.1
    cash = [t for t in fr.data if t.name.startswith("T-bills")]
    np.testing.assert_allclose(cash[0].x, [0.0, 0.08, 0.1])
    np.testing.assert_allclose([c.y[-1] for c in cash], [0.07 + 0.02 / 0.42 * -0.02, -0.3 + 0.02 / 0.42 * 0.12])
    # the PPUT3M fixture window is all before the 2021 launch: hatched as back-tested
    hatch = f["replication"][0].data[2]
    assert hatch.fillpattern.shape and "back-tested" in hatch.name
    assert len(charts.replication_chart(NAV, NAV, "2019-01-08", "PPUT").data) == 2  # launched 2015: no hatch
    fan = f["fan"][0].data[-1]
    never = charts.fan_chart(_boot().assign(p_beat=0.0), 10)
    assert "under 1% at every weight" in never.layout.title.text  # not "peaks at 0% at w = 0"
    assert "beats no haven on" in fan.hovertemplate
    assert list(fan.customdata) == _boot().xs(10, level="horizon")["p_beat"].tolist()
    # the tornado's bars sit side by side (same-sign changes both show); xfmt sets the unit
    assert f["tornado"][0].layout.barmode == "group"
    w_tornado = charts.tornado(pd.DataFrame({"low": [0.0], "high": [0.01]}, index=["m"]), "w*", xfmt=".2%")
    assert w_tornado.layout.xaxis.tickformat == ".2%" and "%{x:+.2%}" in w_tornado.data[0].hovertemplate


def test_the_look_has_one_set_of_colours():
    """The theme, the stylesheet and the charts each hold the colours they need: a change to one must reach the others."""
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    css = dict(re.findall(r"--(\w+): (#\w+);", (APP / "terminal.css").read_text(encoding="utf-8")))
    assert css["text"] == theme["textColor"] == theme["primaryColor"] == charts.SERIES[0]
    assert css["quiet"] == theme["grayTextColor"] == charts.NEUTRAL and css["line"] == theme["borderColor"] == charts.GRID
    assert css["panel"] == theme["secondaryBackgroundColor"] and css["title"] == theme["blueBackgroundColor"]
    assert theme["greenTextColor"] == charts.UP and theme["redTextColor"] == charts.NEG
    assert theme["yellowTextColor"] == charts.STATUS["cost-effective (fragile)"]
    assert not set(charts.STATUS.values()) & set(charts.SERIES)  # they mean better, worse and check


# ---------------------------------------------------------------- app, part (a)


def test_common_candidate_round_trips_through_astuple():
    from dataclasses import astuple

    for c in CANDIDATES.values():
        assert common.candidate_from_tuple(astuple(c)) == c


def test_portfolio_page_builds_the_preset(patched):
    at = _page("portfolio").run()
    assert not at.exception
    assert at.title[0].value == "Portfolio"
    assert at.selectbox(key="preset").options[0] == "S&P 500 index (total return)"  # names, not file names
    at.button(key="build").click().run()
    assert not at.exception
    p = at.session_state["portfolio"]
    # the index itself, not SPY: SPY starts in 1993, and losing 1990-92 flips dao_ch9's published verdict
    assert p.weights == {"^SP500TR": 1.0} and p.value == 1_000_000
    core = at.session_state["core_r"]
    assert core.index[0] == MKT.index[0] and core.index[-1] == MKT.index[-1]
    assert at.session_state["proxied"] == []


def test_seven_day_core_lands_on_trading_days(patched, monkeypatch):
    days = pd.date_range(MKT.index[0], MKT.index[-1])  # a crypto-like ticker: a price every calendar day
    px = pd.DataFrame({"BTC-USD": 100 * 1.001 ** np.arange(len(days))}, days)
    monkeypatch.setattr(common, "prices_cached", lambda tickers: px)
    common.load_portfolio(pd.DataFrame({"ticker": ["BTC-USD"], "weight": [1.0]}))
    core = st.session_state["core_r"]
    assert core.index.equals(MKT.index)  # 252 rows a year, as volatility and the rolling windows assume
    assert (1 + core).prod() == pytest.approx(px["BTC-USD"].iloc[-1] / px["BTC-USD"].iloc[0])  # no weekend is lost


def test_incomplete_downloads_are_retried_not_kept(monkeypatch):
    clock, down, calls = [1000.0], [True], []
    monkeypatch.setattr(common.time, "time", lambda: clock[0])
    monkeypatch.setattr(common.data, "prices", lambda tickers: calls.append(1) or (
        pd.DataFrame() if down[0] else pd.DataFrame({t: [1.0] for t in tickers})))
    st.cache_data.clear()
    cleared: list[int] = []
    monkeypatch.setattr(common.evaluate_cached, "clear", lambda: cleared.append(1))
    assert common.prices_cached(("NEWT",)).empty
    down[0] = False
    assert common.prices_cached(("NEWT",)).empty and len(calls) == 1  # not on every rerun
    clock[0] += common.RETRY_S + 1
    assert not cleared
    assert list(common.prices_cached(("NEWT",))) == ["NEWT"] and len(calls) == 2
    assert cleared == [1]  # and so are the results computed without it
    clock[0] += 3600
    assert list(common.prices_cached(("NEWT",))) == ["NEWT"] and len(calls) == 2  # a complete one is kept
    assert cleared == [1]
    st.cache_data.clear()


def test_results_go_when_only_part_of_the_missing_data_arrives(monkeypatch):
    clock, up, cleared = [1000.0], ["AAA"], []
    monkeypatch.setattr(common.time, "time", lambda: clock[0])
    monkeypatch.setattr(common.data, "prices", lambda tickers: pd.DataFrame({t: [1.0] for t in up}))
    monkeypatch.setattr(common.evaluate_cached, "clear", lambda: cleared.append(1))
    st.cache_data.clear()
    for arrives, clears in ((None, 0), ("BBB", 1), (None, 1), ("CCC", 2), (None, 2)):
        up.extend([arrives] if arrives else [])
        common.prices_cached(("AAA", "BBB", "CCC"))
        clock[0] += common.RETRY_S + 1
        assert list(common.prices_cached(("AAA", "BBB", "CCC"))) == up and len(cleared) == clears
    st.cache_data.clear()


def test_portfolio_page_shares_preset_and_unknown_tickers(patched, monkeypatch, tmp_path):
    at = _page("portfolio").run()
    at.selectbox(key="preset").set_value("tech_concentrated.csv").run()
    at.button(key="build").click().run()
    assert not at.exception
    p = at.session_state["portfolio"]
    shares = {"AAPL": 100, "MSFT": 60, "NVDA": 150, "AMZN": 100, "GOOGL": 100}  # samples/tech_concentrated.csv
    last = fake_prices(tuple(sorted(shares))).iloc[-1]  # each ticker drifts differently: weights are not equal
    value = sum(n * last[t] for t, n in shares.items())
    assert p.value == pytest.approx(value) and set(p.weights) == set(shares)
    assert p.weights["NVDA"] == pytest.approx(150 * last["NVDA"] / value)
    # an unknown ticker is listed and nothing is built
    (tmp_path / "bad.csv").write_text("ticker,weight\nSPY,0.5\nZZZZ,0.5\n")
    monkeypatch.setattr(common, "SAMPLES", tmp_path)
    at = _page("portfolio").run()
    at.button(key="build").click().run()
    assert not at.exception
    assert "portfolio" not in at.session_state
    assert any("ZZZZ" in e.value for e in at.error)


def test_portfolio_page_extra_cash_keeps_its_unit(patched):
    at = _page("portfolio").run()
    at.selectbox(key="preset").set_value("tech_concentrated.csv").run()
    at.number_input(key="cash_usd").set_value(50_000.0).run()
    at.selectbox(key="preset").set_value("sp500.csv").run()
    assert at.number_input(key="cash_w").value == 0.0  # $50,000 does not carry over as a weight
    at.number_input(key="cash_w").set_value(0.2).run()
    at.button(key="build").click().run()
    assert not at.exception
    assert at.session_state["portfolio"].weights == pytest.approx({"^SP500TR": 1 / 1.2, "CASH": 0.2 / 1.2})


def test_portfolio_page_proxy_fill(patched, monkeypatch):
    def late_bnd(tickers: tuple[str, ...]) -> pd.DataFrame:  # BND's first price in 2019
        px = fake_prices(tickers)
        return px.assign(BND=px["BND"].where(px.index >= "2019-01-01"))

    monkeypatch.setattr(common, "prices_cached", late_bnd)
    at = _page("portfolio").run()
    at.selectbox(key="preset").set_value("voo_bnd_60_40.csv").run()
    at.button(key="build").click().run()
    assert at.session_state["proxied"] == [] and at.session_state["core_r"].index[0] >= pd.Timestamp("2019-01-01")
    at.toggle(key="proxy").set_value(True).run()
    at.button(key="build").click().run()
    assert not at.exception
    assert at.session_state["proxied"] == ["BND"] and at.session_state["core_r"].index[0] == MKT.index[0]
    assert any("BND" in c.value and "proxy" in c.value for c in at.caption)  # the back-fill is labelled


class _Upload:
    """The two attributes of st.file_uploader's UploadedFile that read_upload uses."""

    def __init__(self, data: bytes):
        self.size, self._data = len(data), data

    def getvalue(self) -> bytes:
        return self._data


def _app(page: str) -> AppTest:
    """The whole app (entry point, sidebar, preloaded portfolio) on one of its live pages."""
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    return at.switch_page(f"views/{page}.py").run()


def test_overview_opens_without_market_data(monkeypatch):
    """The first screen of a demo: no loader may be called, and the slider moves its sentence."""
    def down(*_a, **_k):
        raise AssertionError("the Overview must not load data")

    for name in ("market", "prices_cached", "haven_px", "pput3m", "validation_cached"):
        monkeypatch.setattr(common, name, down)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception and not at.error and "portfolio" not in at.session_state
    assert at.title[0].value == "11 of 11 put hedges cut growth"
    assert _charts(at) == 2

    def cards() -> dict[str, str]:
        return {m.label: m.value for m in at.metric}

    # the untouched slider is the actual share: the published +41 and -109 bp (table t07c)
    ideal, puts = "Ideal insurance, 3%", "Universa-style puts, 3.33%"
    assert cards()[ideal] == ":green[+41] bp" and cards()[puts] == ":red[-109] bp"
    assert cards()["Option model"] == ":yellow[2 of 3 pass]" and cards()["Roll-day luck"] == "-118 to -108 bp"
    at.slider(key="crash_share").set_value(40).run()
    assert not at.exception and cards()[puts].startswith(":green[+")
    # when to sell the puts: the preset's rule between its two extremes, on the day and a day late
    rules = next(t.value for t in at.table if "a day late (bp)" in t.value.columns)
    assert rules.index.tolist() == ["Never early", "In fifths from 50% of the way", "All at the strike"]
    assert rules["Growth (bp)"].tolist() == [":red[-163]", ":red[-113]", ":red[-87]"]
    assert rules["a day late (bp)"].tolist() == [":red[-163]", ":red[-143]", ":red[-115]"]
    assert rules["Q1 2020"].tolist() == [":green[+15.7%]", ":green[+22.4%]", ":green[+27.4%]"]


def test_put_cards_show_what_they_spend_a_year():
    """The two put cards' sizes do not compare: 3.33% is a fund that spends 6% of itself a month, 0.5% is spent whole every
    month. Side by side, the dearer hedge read as the smaller one."""
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    spend = {m.label: re.findall(r"[\d.]+%", m.proto.delta_description) for m in at.metric[:4]}
    assert list(spend.values()) == [["2.4%"], ["6%"], [], []], spend  # 12 x 6% x 3.33%, 12 x 0.5%; the others buy no puts


def test_overview_words_match_the_published_tables():
    """The claims written out in overview.py (its verdict cards and their help), against the tables it reads: a
    regenerated case study that breaks one fails here."""
    t = common.case_table("t03c_ce_plane").query("core == 'spx'").set_index("candidate")
    assert set(t.index) == set(CANDIDATES)
    puts = list(catalog.PUT_BASED)
    assert len(puts) == 11 and (t.loc[puts, "d_cagr_bp"] < 0).all()  # all eleven built from index puts
    gains = t.loc[t["d_cagr_bp"] > 1]
    assert set(gains.index) == {"gold", "trend"}
    assert 29 <= gains.at["gold", "d_cagr_bp"] <= 37 and 21 <= gains.at["trend", "d_cagr_bp"] <= 29  # a third, a quarter
    f = common.case_table("t03_frontiers").query("core == 'spx'").set_index("candidate")
    assert {common.pct(w) for w in f.loc[puts, "w_star"]} == {0.0}  # at every size tested
    decades = common.case_table("t06b_decades").query("core == 'spx'").set_index("candidate").loc["dao_ch9"]
    assert t.at["dao_ch9", "w_eval"] == "0.50%" and decades["d_2020s_bp"] > 0
    assert (decades[["d_1990s_bp", "d_2000s_bp", "d_2010s_bp"]] < 0).all()
    # what selling in a crash adds, on the day and late, and that no rule beats the S&P 500 over the sample
    r = common.case_table("t08b_selling_rules").set_index("rule")
    assert r.index.tolist() == [catalog.sell_rule(x) for x in catalog.SELL_FROM] and (r["d_cagr_bp"] < 0).all()
    own = r.loc[catalog.sell_rule(catalog.UNIVERSA_SPEC.sell_from)]
    assert own["d_cagr_bp"] == t.at["universa_model", "d_cagr_bp"]
    assert (r.at["never early", "d_cagr_bp"] < own["d_cagr_day_late_bp"] < own["d_cagr_bp"]
            < r.at["all at the strike", "d_cagr_bp"])
    assert {c for c in f.at["gold", "robustness"].split(", ") if c.endswith("fail")} == {
        "rolling10 fail", "since2015 fail", "ex_best_crash_year fail"}
    assert f.at["gold", "verdict"] == "cost-effective (fragile)"
    assert f.at["trend", "verdict"] == "not cost-effective" and -30 < f.at["trend", "d_cagr_p50_bp"] < 0
    assert (t.loc[["pput_idx", "pput3m_idx", "cll_idx"], "d_cagr_bp"] < 0).all()  # Cboe's own
    # the other indices the rule was run on, and how far the far puts are off, from the files that hold them
    assert "In 19 of the 19 other indices the fifths beat never selling early" in (
        ROOT / "figures" / "selling_rules.md").read_text(encoding="utf-8")
    write_up = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    assert "| 0.80 (2018) |" in write_up and "| 1.17 (2013) |" in write_up
    v = common.case_table("t09_validation").set_index("target")
    assert v["passed"].to_dict() == {"PPUT": "yes", "PPUT3M": "yes", "CLL": "no"}
    assert common.pct(v.at["CLL", "te"]) > common.pct(v.at["CLL", "te_tol"])  # it strays too far from month to month ...
    assert (v["dcagr"].map(common.pct).abs() <= v["dcagr_tol"].map(common.pct)).all()  # ... and only that
    d = common.case_table("t07c_dice").query("core == 'spx'").set_index("candidate").loc["universa_model"]
    assert all(common.pct(d[f"haven {k}"]) < 0 for k in ("-15%..0%", "0%..15%", "> 15%"))  # cost in every other kind
    c = common.case_table("t10_scenarios").set_index("window").map(lambda x: common.pct(x) if str(x).endswith("%") else x)
    u, h = c["S&P 500 TR (unhedged)"], c["universa_model at 3.33%"]
    assert (h[["2008", "Q1 2020"]] > u[["2008", "Q1 2020"]]).all() and h["2022"] < u["2022"]


def test_live_pages_open_on_the_preloaded_sample(patched):
    at = _app("diagnostics")
    assert not at.exception and not at.warning
    assert at.session_state["portfolio"].weights == {"^SP500TR": 1.0}
    assert any("S&P 500 TR 100%" in m.value for m in at.markdown)  # the page says what it is showing


def test_choices_survive_a_page_switch(patched):
    at = _app("portfolio")
    at.selectbox(key="preset").set_value("voo_bnd_60_40.csv").run()
    at.number_input(key="value").set_value(250_000.0).run()
    at.slider(key="set_dd_cap").set_value(20).run()
    at.button(key="build").click().run()
    at.switch_page("views/candidates.py").run()
    at.multiselect(key="picks").set_value(["universa_model"]).run()
    at.number_input(key="universa_model:otm0").set_value(25.0).run()
    at.switch_page("views/overview.py").run()  # no settings sidebar here
    at.switch_page("views/portfolio.py").run()
    assert not at.exception
    assert at.selectbox(key="preset").value == "voo_bnd_60_40.csv" and at.number_input(key="value").value == 250_000
    assert at.session_state["settings"]["dd_cap"] == 0.20
    at.switch_page("views/candidates.py").run()
    assert at.multiselect(key="picks").value == ["universa_model"]
    assert at.number_input(key="universa_model:otm0").value == 25.0


def test_a_new_portfolio_brings_its_own_shortlist_and_coverage(patched):
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["prot_put"]).run()
    at.number_input(key="prot_put:coverage").set_value(0.5).run()
    assert at.number_input(key="prot_put:coverage").value == 0.5  # a rerun keeps the edit
    at.session_state["portfolio"], at.session_state["core_r"] = _core(0.3)
    at.run()
    assert not at.exception
    assert "trend" in at.multiselect(key="picks").value and "prot_put" not in at.multiselect(key="picks").value
    at.multiselect(key="picks").set_value(["prot_put"]).run()
    assert at.number_input(key="prot_put:coverage").value == pytest.approx(0.3, abs=0.01)  # the new downside beta


def test_a_changed_setting_moves_defaults_but_not_the_users_choice(patched):
    at = _seeded("candidates")
    at.session_state["core_r"] = at.session_state["core_r"].where(lambda r: r.index < "2019", lambda r: r / 2)
    at.run()  # a downside beta that depends on the dates
    at.multiselect(key="picks").set_value(["prot_put"]).run()
    whole = at.number_input(key="prot_put:coverage").value
    at.session_state["settings"] = dict(common.DEFAULTS, start=pd.Timestamp("2019-01-02").date())
    at.run()
    assert not at.exception and at.number_input(key="prot_put:coverage").value < whole  # untouched: it moves
    at.number_input(key="prot_put:coverage").set_value(1.5).run()
    at.session_state["settings"] = dict(common.DEFAULTS)
    at.run()
    assert at.number_input(key="prot_put:coverage").value == 1.5  # typed: it stays


def test_stress_lab_keeps_its_candidate_when_a_setting_changes(patched):
    at = _app("candidates")
    at.multiselect(key="picks").set_value(["tbills", "gold"]).run()
    at.button(key="evaluate").click().run()
    at.switch_page("views/stress_lab.py").run()
    best = at.selectbox(key="stress_candidate").value
    assert best in ("tbills", "gold")  # the best of the last Evaluate
    at.number_input(key="set_tc").set_value(5.0).run()
    assert not at.exception and at.selectbox(key="stress_candidate").value == best
    at.selectbox(key="stress_candidate").set_value("prot_put").run()
    at.number_input(key="set_tc").set_value(3.0).run()
    assert not at.exception and at.selectbox(key="stress_candidate").value == "prot_put"


def test_upload_becomes_the_selected_portfolio_and_survives_a_page_switch(patched):
    at = _app("portfolio")
    at.file_uploader(key="upload").set_value(("mine.csv", b"ticker,weight\nAAA,0.7\nBBB,0.3\n", "text/csv")).run()
    assert not at.exception and at.selectbox(key="preset").value == "Uploaded: mine.csv"
    assert at.dataframe[0].value["ticker"].tolist() == ["AAA", "BBB"]
    at.switch_page("views/diagnostics.py").run()
    at.switch_page("views/portfolio.py").run()
    assert at.selectbox(key="preset").value == "Uploaded: mine.csv"
    assert at.dataframe[0].value["ticker"].tolist() == ["AAA", "BBB"]
    # a file that is not holdings says so and leaves the table alone
    at.file_uploader(key="upload").set_value(("bad.csv", b"name,price\nx,1\n", "text/csv")).run()
    assert not at.exception and any("bad.csv" in e.value for e in at.error)
    assert at.dataframe[0].value["ticker"].tolist() == ["AAA", "BBB"]


def test_kept_editor_reopens_on_the_last_table(patched):
    def page() -> None:
        import pandas as pd
        import streamlit as st

        import common

        common.kept_editor(pd.DataFrame({"x": [1]}), "table", st.session_state["source"])

    at = AppTest.from_function(page, default_timeout=TIMEOUT)
    at.session_state["source"] = "a"
    at.session_state["table"] = ("a", pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [7]}))  # left with x edited to 7
    assert at.run().dataframe[0].value["x"].tolist() == [7]
    at.session_state["source"] = "b"  # another source starts from its own data
    assert at.run().dataframe[0].value["x"].tolist() == [1]


def test_read_upload_is_a_trust_boundary():
    assert common.read_upload(_Upload("\ufeffticker,weight\nSPY,1\n".encode())) == "ticker,weight\nSPY,1\n"
    with pytest.raises(ValueError, match="1 MB"):
        common.read_upload(_Upload(b"x" * (common.MAX_UPLOAD + 1)))
    with pytest.raises(ValueError, match="UTF-8"):
        common.read_upload(_Upload(b"\xff\xfe\x00bad"))


def test_samples_are_valid_holdings():
    from insureport.portfolio import parse_holdings

    files = sorted((ROOT / "samples").glob("*.csv"))
    assert [f.name for f in files] == ["sp500.csv", "tech_concentrated.csv", "voo_bnd_60_40.csv"]
    assert parse_holdings((ROOT / "samples" / "voo_bnd_60_40.csv").read_text())["ticker"].tolist() == ["VOO", "BND"]


def test_diagnostics_of_cash_shows_no_nan(patched):
    at = _seeded("diagnostics")
    p = Portfolio({"CASH": 1.0}, 1_000_000.0)
    at.session_state["portfolio"] = p
    at.session_state["core_r"] = portfolio.core_returns(p, pd.DataFrame(), MKT["rf"])[0]
    at.run()
    assert not at.exception and at.metric and not any("nan" in str(m.value) for m in at.metric)


def test_diagnostics_page_shows_its_metric_cards(patched):
    at = _seeded("diagnostics").run()
    assert not at.exception
    assert at.title[0].value == "Diagnostics"
    labels = {m.label for m in at.metric}
    assert {"CAGR", "Arithmetic mean", "Volatility tax", "Max drawdown", "Time under water", "Longest recovery",
            "Beta", "Downside beta", "HHI", "Effective N", "Top 5",
            "Hedge notional", "SPX contracts", "XSP contracts"} <= labels
    # the annual bars and both lines come from the full calendar years (2019 alone: 2018 starts on the first row)
    full = metrics.full_year_returns(metrics.nav_from_returns(_core()[1]))
    bars = next(_spec(c) for c in at.get("plotly_chart") if "arithmetic mean" in json.dumps(_spec(c)["data"]))
    bar, arith, geo = bars["data"]
    np.testing.assert_allclose(_y(bar), full.to_numpy(), rtol=1e-12)
    assert _y(arith)[0] == pytest.approx(full.mean())
    assert _y(geo)[0] == pytest.approx((1 + full).prod() ** (1 / len(full)) - 1)
    assert next(m.value for m in at.metric if m.label == "Arithmetic mean") == f"{full.mean():.2%}"


def test_pages_stop_without_a_portfolio(patched):
    for name in ("diagnostics", "candidates", "stress_lab"):
        at = _page(name).run()
        assert not at.exception, name
        assert any("Portfolio" in w.value for w in at.warning), name
        assert not at.metric, name


# ---------------------------------------------------------------- app, part (b)


def _charts(node: Any) -> int:
    """Plotly charts drawn under an AppTest node (the page or one tab)."""
    return len(node.get("plotly_chart"))


def _hover(at: AppTest, title: str) -> str:
    """The help text of the page's panel whose title holds `title`."""
    return next(h.proto.help for h in at.header if title in h.value)


def test_a_budget_of_cash_offers_no_split_of_the_month(patched):
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["universa_model", "prot_put", "dao_ch9"]).run()
    assert not at.exception
    split = {n.key for n in at.number_input if n.key.endswith(":buys")}
    assert split == {"universa_model:buys", "prot_put:buys"}  # the Deep OTM puts spend all their cash at once


def test_candidates_page_evaluates_into_a_ranked_table(patched):
    at = _seeded("candidates").run()
    assert not at.exception
    assert at.title[0].value == "Candidates"
    picks = at.multiselect(key="picks")
    assert {"tbills", "universa_model", "gold"} <= set(picks.value)  # the shortlist, pre-selected (downside beta 0.9)
    picks.set_value(["tbills", "universa_model", "prot_put"]).run()
    # the expanders' edits reach the engine: OTM in percent, monetize 0 = off, an overlay's coverage
    # and slices from a share of the way to the strike in percent, 0 = off (one selling rule at a time)
    assert at.number_input(key="universa_model:slices").value == 50 and at.number_input(key="prot_put:slices").value == 0
    assert at.number_input(key="universa_model:buys").value == 4
    at.number_input(key="universa_model:otm0").set_value(25.0)
    at.number_input(key="universa_model:monetize").set_value(5.0)
    at.number_input(key="universa_model:slices").set_value(0.0)
    at.number_input(key="universa_model:buys").set_value(1)
    at.number_input(key="prot_put:coverage").set_value(0.5)
    at.number_input(key="prot_put:slices").set_value(80.0)
    at.button(key="evaluate").click().run()
    assert not at.exception
    ev = at.session_state["evaluated"]
    assert set(ev) == {"tbills", "universa_model", "prot_put"}
    spec = common.candidate_from_tuple(ev["universa_model"]["args"].params).spec
    assert (spec.legs[0].otm, spec.monetize_mult, spec.sell_from, spec.buys_per_month) == (0.25, 5.0, None, 1)
    assert ev["prot_put"]["args"].cover == 0.5
    spec = common.candidate_from_tuple(ev["prot_put"]["args"].params).spec
    assert (spec.monetize_mult, spec.sell_from, spec.buys_per_month) == (None, 0.8, 4)
    tables = [df.value for df in at.dataframe]
    first, ranked = tables[1], next(t for t in tables if "w_cap" in t.columns)  # after the shortlist's reasons
    assert {"verdict", "weight held", "held_bp", "dd_change", "crash_change", "why"} <= set(first)
    assert set(ranked["candidate"]) == {CANDIDATES[k].name for k in ev}  # names, not keys
    assert any("critic_sleeve_sharpe" in t.columns for t in tables)  # the critic's scorecard
    # two years of fixture judge nothing; the T-bill comparisons come with the weight they are read at
    assert "0 pass, 0 fragile, 0 fail, 3 too short" in [h.value for h in at.header]
    # the three denominators (option sleeves): the premium one for the premium-mode sleeve, n/a for an overlay
    den = next(t for t in tables if "net return on premium" in t.columns).set_index("candidate")
    a = ev["universa_model"]["args"]
    sleeve, cal = common.sleeve_cached(at.session_state["core_r"], a.params, a.pricing, a.chain_path, a.cover)
    rop = den.at[CANDIDATES["universa_model"].name, "net return on premium"]
    assert -1 <= rop and rop == pytest.approx(catalog.return_on_premium(sleeve, MKT["rf"], cal))
    assert np.isnan(den.at[CANDIDATES["prot_put"].name, "net return on premium"])
    assert any("universa_reported" in t.columns for t in tables)  # the self-reported known-answer table
    assert _charts(at) >= 5  # the bars, the cost-effectiveness plane and one payoff scatter per candidate
    # a rejected haven is shown at the weight it was tested at, not at 0 change (w* = 0)
    assert (first["held_bp"] != 0).all() and (first["weight held"] > 0).all()
    rej = [k for k, e in ev.items() if e["row"]["w_star"] == 0]
    plane = next(d for c in at.get("plotly_chart") for d in _spec(c)["data"] if d["name"] == "candidates")
    at_y = dict(zip([c[0] for c in plane["customdata"]], _y(plane)))
    assert rej and all(at_y[CANDIDATES[k].name] == pytest.approx(catalog.ce_point(ev[k]["row"])["d_cagr_bp"]) != 0
                       for k in rej)
    # changed picks or parameters: the old results stay, marked as such
    assert not at.warning
    at.number_input(key="universa_model:otm0").set_value(30.0).run()
    assert any("changed since the last Evaluate" in w.value for w in at.warning)
    at.number_input(key="universa_model:otm0").set_value(25.0).run()
    assert not at.warning
    # a rebuilt portfolio (here a 30% SPY core) no longer shows the old ranking: Evaluate again
    at.session_state["core_r"] = _core(0.3)[1]
    at.run()
    assert not at.exception
    assert any("Evaluate" in i.value for i in at.info)
    assert not any("verdict" in df.value.columns for df in at.dataframe) and _charts(at) == 0


def test_candidates_sidebar_rebalance_replaces_the_preset_selectors(patched):
    at = _seeded("candidates")
    at.session_state["settings"] = {**common.DEFAULTS, "rebalance": "monthly"}
    at.run()
    assert not at.exception
    assert not any(sb.key.endswith(":rebalance") for sb in at.selectbox)  # nothing to edit that would be ignored
    assert any("Rebalance: monthly" in c.value for c in at.caption)


def test_candidates_chain_picker_lists_csv_and_zip_files(patched, monkeypatch, tmp_path):
    (tmp_path / "chains").mkdir()
    for name in ("a.csv", "b.ZIP", "c.txt"):
        (tmp_path / "chains" / name).write_text("x")
    monkeypatch.setenv("INSUREPORT_DATA_DIR", str(tmp_path))
    at = _seeded("candidates").run()
    assert not at.exception
    assert at.selectbox(key="chain").options == [
        "modelled", "real quotes: a.csv", "real quotes: b.ZIP"]


def test_a_real_chain_run_says_how_much_of_it_the_model_priced(patched, monkeypatch, tmp_path):
    (tmp_path / "chains").mkdir()
    fixture = Path(__file__).parent / "fixtures" / "chains" / "hod_level2.csv"  # one quote date, 2019-01-18
    (tmp_path / "chains" / "one_day.csv").write_bytes(fixture.read_bytes())
    monkeypatch.setenv("INSUREPORT_DATA_DIR", str(tmp_path))
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["prot_put", "gold"]).run()
    at.button(key="evaluate").click().run()
    assert any("not traded quotes" in c.value for c in at.caption)  # the model alone
    at.selectbox(key="chain").set_value("one_day.csv").run()
    at.button(key="evaluate").click().run()
    assert not at.exception
    said = [c.value for c in at.caption if c.value.startswith("Real quotes from one_day.csv")]
    a = at.session_state["evaluated"]["prot_put"]["args"]
    sleeve, _ = common.sleeve_cached(at.session_state["core_r"], a.params, a.pricing, a.chain_path, a.cover)
    share = (sleeve.attrs["fallback_quotes"][sleeve.attrs["coverage"] > 0] == 0).mean()  # not the days before a roll
    assert share < 0.1 and len(said) == 1 and said[0].endswith(f"{CANDIDATES['prot_put'].name} {share:.1%}")
    assert "Gold" not in said[0] and not any("not traded quotes" in c.value for c in at.caption)


def test_an_edited_overlay_keeps_one_put_per_unit_of_coverage(patched):
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["prot_put", "collar", "universa_model"]).run()
    presets = {k: common.candidate_from_tuple(common.eval_args(c, common.DEFAULTS, 1.0).params).spec
               for k, c in CANDIDATES.items() if c.spec}
    for key, i, months in (("prot_put", 0, 3), ("collar", 0, 1), ("universa_model", 0, 2)):
        at.number_input(key=f"{key}:tenor{i}").set_value(months + (key == "universa_model"))
        at.number_input(key=f"{key}:hold{i}").set_value(months)
    at.run()
    at.button(key="evaluate").click().run()
    assert not at.exception
    ev, core = at.session_state["evaluated"], at.session_state["core_r"]
    for key in ("prot_put", "collar"):  # quarterly puts held to expiry, and the collar's put made monthly
        a = ev[key]["args"]
        sleeve, _ = common.sleeve_cached(core, a.params, a.pricing, a.chain_path, a.cover)
        held = sleeve.attrs["coverage"] / a.cover
        held = held[held.cumsum() > 0].iloc[15:]  # from the fourth weekly quarter on
        assert len(held) > 400 and held.between(0.7, 1.4).all(), key  # one put per unit, drifting from the stock
    assert "collar:slices" not in {n.key for n in at.number_input}  # it would leave the sold call or put uncovered
    ladder = common.candidate_from_tuple(ev["universa_model"]["args"].params).spec.legs[0]
    assert ladder.every_months == presets["universa_model"].legs[0].every_months  # a premium ladder is the preset's


def test_stress_lab_tabs_render(patched):
    at = _seeded("stress_lab").run()
    assert not at.exception
    assert at.title[0].value == "Stress lab"
    assert at.selectbox(key="stress_candidate").value == "universa_model"
    assert [t.label for t in at.tabs] == ["Frontier", "Bootstrap", "Crash odds", "Robustness", "Sensitivity"]
    frontier, boot, dice, robust, sens = at.tabs
    assert _charts(frontier) == 1 and len(frontier.metric) >= 4  # the T-bill comparisons as metric cards
    assert _charts(boot) == 0 and any("2 rebalance periods" in c.value for c in boot.caption)  # two years: no fans
    assert len(boot.dataframe) == 1 and any("one full calendar year, 2019" in c.value for c in boot.caption)
    bt = boot.dataframe[0].value.set_index("years drawn")
    assert bt.index.tolist() == ["as it happened", "years reshuffled", "no crash years"] and np.isfinite(bt["cagr_p50"]).all()
    assert _charts(dice) == 3  # the regime frequencies, the dice and the crash-frequency sweep
    assert _charts(robust) == 0 and len(robust.dataframe) == 3  # decades, roll days, selling rules; no 10-year window
    assert [y in c.value for y, c in zip(("takes 1,260", "takes 2,520"), robust.caption)] == [True, True]
    assert any("not your portfolio" in c.value for c in dice.caption)  # the example says whose returns it uses
    # the page's run, from the cache: the preset at the default settings, coverage = the core's downside beta
    core = at.session_state["core_r"]
    beta = metrics.downside_beta(core.iloc[1:], MKT["spxtr"].pct_change())
    args = common.eval_args(CANDIDATES["universa_model"], common.DEFAULTS, common.coverage(beta))
    row = common.evaluate_cached(core, *args)
    w_s, table = catalog.w_eval(row), row["_table"]
    assert w_s == catalog.W_UNIVERSA  # the headline's weight on every tab, not the smallest one tested
    base = (table.at[w_s, "cagr"] - table.at[0.0, "cagr"]) * 1e4  # dCAGR at w_s, bp/yr
    # each offset rebuilds the sleeve: path dependence shows
    offs = robust.dataframe[1].value.set_index("rolled later by (business days)").iloc[:, 0]
    assert offs.index.tolist() == [0, 1, 2, 3] and offs.nunique() == 4 and offs[0] == pytest.approx(base)
    sold = robust.dataframe[2].value.set_index("puts sold")  # the same puts under other selling rules, the haven's own marked
    assert sold.index.tolist() == ["never early", "in fifths from 25% of the way", "in fifths from 50% of the way (as set)",
                                   "in fifths from 75% of the way", "all at the strike"]
    assert sold.columns.tolist() == ["growth (bp)", "in crashes", "calm years"]  # short enough to fit beside the sidebar
    assert sold.iloc[2, 0] == pytest.approx(base) and sold.iloc[2, 1] == pytest.approx(common.held(row)["crash_change"])
    assert sold.iloc[:3, 0].nunique() == 3 and np.isfinite(sold.to_numpy(float)).all()  # Q4 2018 went over half the way
    assert _charts(sens) == 0  # on demand
    assert "purchases 1, 2 or 3 business days later; crash sales one or two days late" in _hover(at, "Other option prices")
    at.button(key="run_sensitivity").click().run()
    assert not at.exception
    assert _charts(at.tabs[4]) == 1  # the tornado of dCAGR; w* is 0 throughout, so a line says so
    assert any("No chart for the best weight" in c.value for c in at.tabs[4].caption)
    res = at.session_state["sensitivity"][("universa_model", args, common.fingerprint(core))]
    assert {"bought 1 day later", "bought 2 days later", "crash sales 1 day late"} <= set(res["setting"])
    assert len(res) == 18  # m, h, nu and the day of the week, four settings each, and crash sales one or two days late
    got = res.set_index("setting")[f"change in CAGR at {w_s:.2%} (bp a year)"]
    assert got["bought 0 days later"] == pytest.approx(base)
    late = common.sleeve_cached(core, args.params, (*args.pricing, 1), None, args.cover)[0]
    assert not late.equals(common.sleeve_cached(core, args.params, args.pricing, None, args.cover)[0])  # it reaches the engine
    # a hedge with a sold option has no selling rule to compare
    at.selectbox(key="stress_candidate").set_value("collar").run()
    assert not at.exception and len(at.tabs[3].dataframe) == 2
    assert "purchases" in _hover(at, "Other option prices") and "crash sales" not in _hover(at, "Other option prices")
    at.selectbox(key="stress_candidate").set_value("tbills").run()
    assert not at.exception and "purchases" not in _hover(at, "Other option prices")
    at.selectbox(key="stress_candidate").set_value("universa_model").run()
    # estimated mode reads the dice table off this backtest: only 2019 is a full year (> 15%), the other regimes
    # are left for the user to fill, so the page warns and draws only the regime frequencies
    at.radio(key="dice_mode").set_value("estimated").run()
    assert not at.exception
    dice = at.tabs[2]
    assert any("Fill it in" in w.value for w in dice.warning) and _charts(dice) == 1
    tbl = dice.dataframe[0].value
    returns = tbl[["core", "haven"]].to_numpy(float)
    assert np.isfinite(returns[-1]).all() and np.isnan(returns[:-1]).all()
    # the editor keeps its identity on the next run (the cartoon widgets are gone by then): a first edit sticks
    editor_id = dice.dataframe[0].proto.id
    at.run()
    assert at.tabs[2].dataframe[0].proto.id == editor_id
    # a sweep belongs to its sample: kept across reruns, but another start date leaves the Sensitivity tab empty
    assert _charts(at.tabs[4]) == 1
    at.session_state["core_r"] = at.session_state["core_r"].loc["2019-01-01":]
    at.run()
    assert not at.exception and _charts(at.tabs[4]) == 0


def test_estimated_dice_say_when_the_haven_column_holds_the_core(patched):
    at = _seeded("stress_lab")
    at.session_state["stress_candidate"] = "tbills"
    for funding, said in (("carve_out", False), ("relever", True)):
        at.session_state["settings"] = dict(common.DEFAULTS, leverage=True, funding=funding)
        at.session_state["dice_mode"] = "estimated"
        at.run()
        assert not at.exception
        core, haven = at.tabs[2].dataframe[0].value[["core", "haven"]].to_numpy(float)[-1]
        assert (haven > 0.5 * core) == said  # 2019: T-bills alone, or on top of the core they were borrowed for
        assert any("Haven column: portfolio plus haven" in c.value for c in at.tabs[2].caption) == said


def test_the_crash_frequency_chart_shows_a_haven_the_dice_reject(patched):
    at = _seeded("stress_lab")
    for haven in ("alpha", "store_of_value"):  # best weight 0: the chart still needs the haven's line, not only w = 0
        at.session_state["dice_haven"] = haven
        at.run()
        assert not at.exception
        assert next(m.value for m in at.tabs[2].metric if m.label == "Best weight") == "0.00%"
        names = [t["name"] for t in json.loads(at.tabs[2].get("plotly_chart")[-1].proto.spec)["data"]]
        assert names == ["w = 0.00%", "w = 2.50%", "w = 5.00%"]


@pytest.mark.parametrize("p0", [np.nan, 0.9], ids=["cleared", "sums past 100%"])
def test_dice_asks_for_valid_probabilities(patched, p0):
    at = _seeded("stress_lab").run()
    key, table, _ = at.session_state["dice_table"]
    bad = table.copy()
    bad.loc[0, "p"] = p0
    at.session_state["dice_table"] = (key, bad, bad)
    at.run()
    assert not at.exception
    assert any("must add up to 100%" in w.value for w in at.tabs[2].warning) and _charts(at.tabs[2]) == 1


def test_events_rebalancing_is_for_havens_with_options(patched):
    # option roll days: a haven without options would never be rebalanced, and its implied years would be nonsense
    events = dict(common.DEFAULTS, rebalance="events")
    assert common.rebalance_rule(CANDIDATES["tbills"], events) == "annual"
    assert common.rebalance_rule(CANDIDATES["universa_model"], events) == "events"
    assert common.rebalance_rule(CANDIDATES["tbills"], dict(events, rebalance="monthly")) == "monthly"
    at = _seeded("candidates")
    at.session_state["settings"] = events
    at.run()
    at.multiselect(key="picks").set_value(["tbills", "universa_model"]).run()
    at.button(key="evaluate").click().run()
    assert not at.exception and any("its own: no roll days" in c.value for c in at.caption)
    ev = at.session_state["evaluated"]
    assert [common.candidate_from_tuple(ev[k]["args"].params).rebalance for k in ("tbills", "universa_model")] == [
        "annual", "events"]
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["tbills", "universa_model"]).run()
    assert common.RULES["events"] not in at.selectbox(key="tbills:rebalance").options
    assert common.RULES["events"] in at.selectbox(key="universa_model:rebalance").options


def test_a_missing_series_is_named_and_its_results_expire(patched, monkeypatch):
    partial = MKT.copy()
    partial.attrs = {**MKT.attrs, "warnings": ["vix3m: no data", "spx: a note"]}
    monkeypatch.setattr(common, "market", lambda: partial)
    at = _app("candidates")
    assert any(w.value.startswith("Not downloaded: VIX3M. ") for w in at.sidebar.warning)
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["tbills"]).run()
    at.button(key="evaluate").click().run()
    assert at.session_state["evaluated"] and not at.info
    monkeypatch.setattr(common, "market", lambda: MKT)  # it arrives: the old results ask for a new run
    at.run()
    assert not at.exception and any("data changed" in i.value for i in at.info)
    assert at.session_state["picks"] == ["tbills"]  # the same portfolio: the user's own choice stays


def test_a_verdict_comes_with_its_reason(patched, monkeypatch):
    real = catalog.evaluate
    monkeypatch.setattr(catalog, "evaluate", lambda c, *a, **k: real(c, *a, **k) | (
        {"verdict": "cost-effective (fragile)", "robustness": "rolling10 n/a, since2015 fail, mid_fills pass"}
        if c.key == "gold" else {"verdict": "not cost-effective"}))
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["gold", "tbills"]).run()
    at.button(key="evaluate").click().run()
    assert not at.exception and "0 pass, 1 fragile, 1 fail" in [h.value for h in at.header]
    why = next(t.value for t in at.dataframe if "crash_change" in t.value.columns).set_index("candidate")["why"]
    assert why[CANDIDATES["gold"].name] == "1 of 2 checks failed"
    row = {"verdict": "cost-effective (fragile)", "w_star": 0.1,
           "robustness": "rolling10 n/a, since2015 fail, mid_fills pass"}
    assert common.reason(row) == "1 of 2 checks failed"
    assert common.reason(row | {"verdict": "not cost-effective"}) == "median path loses"
    assert common.reason(row | {"verdict": "not cost-effective", "w_star": 0.0}) == "every size loses"
    coarse = {"verdict": "not cost-effective", "w_star": 0.0,
              "notes": f"x; {catalog.COARSE}: 0.05% raises growth by 1.0 bp a year"}
    assert common.reason(row | coarse) == "only a smaller size gains"
    short = {"verdict": "insufficient history", "robustness": "not run", "w_star": 0.0}
    assert common.reason(short | {"years": 7.4}) == "under 10 years"
    assert common.reason(short | {"years": 12}) == "no crash in sample"


def test_a_pass_at_100_percent_is_called_another_portfolio(patched):
    p = Portfolio({"SPY": 0.1, "CASH": 0.9}, 1_000_000.0)  # nearly all cash: gold's best weight is all of it
    core = portfolio.core_returns(p, fake_prices(("SPY",)), MKT["rf"])[0]
    for page, start in (("candidates", f"{CANDIDATES['gold'].name}: "), ("stress_lab", "")):
        at = _page(page)
        at.session_state["portfolio"], at.session_state["core_r"], at.session_state["proxied"] = p, core, []
        at.session_state["picks"], at.session_state["stress_candidate"] = ["gold", "tbills"], "gold"
        at.run()
        if page == "candidates":
            at.button(key="evaluate").click().run()
            assert at.session_state["evaluated"]["gold"]["row"]["w_star"] == 1
        assert not at.exception
        assert sum(start in c.value and catalog.REPLACES in c.value for c in at.caption) == 1


def test_return_on_premium_is_na_under_a_band(patched):
    at = _seeded("candidates")
    at.session_state["settings"] = dict(common.DEFAULTS, band=0.25)  # refills the calendar does not list
    at.run()
    at.multiselect(key="picks").set_value(["universa_model"]).run()
    at.button(key="evaluate").click().run()
    den = next(t.value for t in at.dataframe if "net return on premium" in t.value.columns)
    assert not at.exception and den["net return on premium"].isna().all()


def test_short_samples_ask_for_wider_dates(patched):
    for page in ("diagnostics", "candidates", "stress_lab"):
        at = _seeded(page)
        at.session_state["core_r"] = at.session_state["core_r"].iloc[:20]
        at.run()
        assert not at.exception and not at.metric
        assert any("20 trading days" in w.value and "Fill short histories" in w.value for w in at.warning), page
        at = _seeded(page)  # enough history, but the sidebar's dates cut it
        at.session_state["settings"] = dict(common.DEFAULTS, start=pd.Timestamp("2019-12-02").date())
        at.run()
        assert not at.exception and any("Widen the dates" in w.value for w in at.warning), page
    args = common.eval_args(CANDIDATES["tbills"], common.DEFAULTS, 1.0)  # a haven listed 100 days ago is turned down
    with pytest.raises(ValueError, match="shares 100 trading days"):
        common.evaluate_cached(_core(1.0)[1].iloc[-100:], *args)


def test_a_sample_without_a_full_calendar_year_says_so(patched):
    dates = dict(common.DEFAULTS, start=pd.Timestamp("2018-06-01").date(), end=pd.Timestamp("2019-11-29").date())
    at = _seeded("candidates")
    at.session_state["settings"] = dates
    at.run()
    at.multiselect(key="picks").set_value(["tbills"]).run()
    at.button(key="evaluate").click().run()
    assert not at.exception and any("No full calendar year" in c.value for c in at.caption)
    lab = _seeded("stress_lab")
    lab.session_state["settings"] = dates
    lab.run()
    assert not lab.exception and not lab.tabs[1].dataframe  # no empty table
    assert any("no full calendar year" in c.value for c in lab.tabs[1].caption)


def test_stress_lab_draws_fans_from_enough_periods(patched):
    at = _seeded("stress_lab")
    at.session_state["settings"] = dict(common.DEFAULTS, rebalance="monthly")
    at.run()
    assert not at.exception and _charts(at.tabs[1]) == 3  # 5 / 10 / 20 years
    assert not any("No fan charts" in c.value for c in at.tabs[1].caption)


@pytest.mark.parametrize(("core", "haven", "side"), [
    ([-0.3, -0.05, 0.08, 0.25], [9.0, -1.0, -1.0, -1.0], "above"),  # insurance: pays in crashes
    ([-0.3, -0.05, 0.08, 0.25], [-0.5, 0.0, 0.12, 0.3], "below"),  # leverage: worse in crashes, better otherwise
])
def test_breakeven_card_says_which_side_helps(patched, core, haven, side):
    at = _seeded("stress_lab").run()
    key, table, _ = at.session_state["dice_table"]
    mine = table.assign(core=core, haven=haven)
    at.session_state["dice_table"] = (key, mine, mine)
    at.run()
    card = {m.label: m for m in at.tabs[2].metric}
    pi, p = scenarios.breakeven_crash_freq(mine["p"], mine["core"], mine["haven"]), mine["p"].to_numpy()
    assert 0 < pi < 1 and f"helps {side} it" in card["Break-even crash rate"].delta
    for share in (pi - 0.01, pi + 0.01):  # the card's side is the side where a sliver of the haven raises growth
        q = np.r_[share, p[1:] / p[1:].sum() * (1 - share)]
        assert scenarios.cost_effective(q, mine["core"], mine["haven"]) == ((share > pi) == (side == "above"))


def test_stress_lab_rolling_windows_fill_on_a_long_sample(patched, monkeypatch):
    idx = pd.bdate_range("2004-01-01", "2019-12-31")  # 16 years: both rolling windows fill
    spxtr = pd.Series(100 * np.cumprod(1 + np.random.default_rng(0).normal(0.0003, 0.01, len(idx))), idx)
    long = pd.DataFrame({"spx": spxtr, "spxtr": spxtr, "rf": 0.02})
    monkeypatch.setattr(common, "market", lambda: long)
    monkeypatch.setattr(common, "haven_px", lambda: pd.DataFrame(index=idx))  # T-bills need none
    at = _page("stress_lab")
    at.session_state["portfolio"], at.session_state["proxied"] = Portfolio({"SPY": 1.0}, 1_000_000.0), []
    at.session_state["core_r"] = spxtr.pct_change().fillna(0.0)
    at.session_state["stress_candidate"] = "tbills"
    at.run()
    assert not at.exception
    rolling = [_y(_spec(c)["data"][0]) for c in at.tabs[3].get("plotly_chart")]
    assert [len(y) for y in rolling] == [len(idx) - 252 * 5, len(idx) - 252 * 10]  # one point per full window
    assert [_spec(c)["data"][0]["name"] for c in at.tabs[3].get("plotly_chart")] == ["w = 5.00%"] * 2
    assert all(np.isfinite(y).all() for y in rolling)


def _coverage(at: AppTest) -> pd.DataFrame:
    """The Methodology page's data-coverage table."""
    return next(df.value for df in at.dataframe if "first date in the panel" in df.value.columns).set_index("series")


def test_methodology_renders_the_validation_table(patched, monkeypatch):
    at = _page("methodology").run()
    assert not at.exception
    assert at.title[0].value == "Methodology"
    tables = [df.value for df in at.dataframe]
    v = next(t for t in tables if "result" in t.columns)
    assert v["result"].tolist() == ["FAIL", "PASS", "FAIL"]
    # the rule on purchases names the presets it is not true of
    assert {k for k, c in CANDIDATES.items() if c.spec and c.spec.buys_per_month == 1} == {"dao_ch9", "tail_proxy"}
    bought = at.table[0].value.at["Purchases", "rule"]
    assert "Deep OTM" in bought and "TAIL proxy" in bought
    assert (_coverage(at)["before it"] == "").all()  # the fixture's term structure is native throughout
    assert _charts(at) == 3  # PPUT, PPUT3M and CLL replication
    # a back-filled series is flagged in the coverage table
    raw = RAW.assign(vix1y=RAW["vix1y"].where(np.arange(len(RAW)) >= 200))  # VIX1Y from row 200 (300 overlap rows)
    mkt = pricing.fill_term_structure(raw)
    mkt.attrs["first_dates"] = {c: raw[c].first_valid_index() for c in raw}
    monkeypatch.setattr(common, "market", lambda: mkt)
    at = _page("methodology").run()
    assert not at.exception and not at.info
    cov = _coverage(at)
    assert cov.at["vix1y", "first date in the panel"] == RAW.index[200]
    assert cov.at["vix1y", "before it"].startswith("filled from") and cov.at["vix9d", "before it"] == ""


def test_methodology_warns_when_validation_cannot_run(patched, monkeypatch):
    def fail(m: float, nu: float, h: float) -> pd.DataFrame:
        raise ValueError("the CLL replica and mkt['cll'] share no date")

    monkeypatch.setattr(common, "validation_cached", fail)
    at = _page("methodology").run()
    assert not at.exception
    assert any("Validation not available" in w.value for w in at.warning)
    assert not any("result" in df.value.columns for df in at.dataframe)
    assert _charts(at) == 3 and len(_coverage(at))  # the rest still renders


def test_entry_point_sidebar_holds_the_settings(patched):
    at = _app("portfolio")
    assert not at.exception
    assert at.title[0].value == "Portfolio"
    s = at.session_state["settings"]
    assert (s["dd_cap"], s["funding"], s["h"], s["m"], s["rebalance"]) == (
        0.30, "carve_out", catalog.H_DEFAULT, pricing.SKEW_MULT, "preset")
    assert "Option model: :yellow[1 of 3 pass]" in [m.value for m in at.sidebar.markdown]  # counted as on the Overview
    # relever needs the leverage toggle: off, the radio is disabled and a relever choice left on it is ignored
    assert at.radio(key="set_funding").disabled
    at.toggle(key="set_leverage").set_value(True).run()
    at.radio(key="set_funding").set_value("relever").run()
    assert at.session_state["settings"]["funding"] == "relever"
    at.toggle(key="set_leverage").set_value(False).run()
    assert at.session_state["settings"]["funding"] == "carve_out"
    at.switch_page("views/diagnostics.py").run()
    assert not at.exception and at.title[0].value == "Diagnostics"


def test_entry_point_banner_passes_on_the_sidebar_assumptions(patched, monkeypatch):
    seen = []
    monkeypatch.setattr(common, "validation_cached",
                        lambda m, nu, h: seen.append((m, nu, h)) or VALIDATION.assign(passed=True))
    at = _app("portfolio")
    assert not at.exception
    assert "Option model: :green[3 of 3 pass]" in [m.value for m in at.sidebar.markdown]
    assert seen == [(pricing.SKEW_MULT, 1.0, 0.0)]  # the sidebar's m and nu; h 0, Cboe's own fill convention


def test_entry_point_stops_with_an_error_when_the_market_panel_cannot_load(patched, monkeypatch):
    def down() -> pd.DataFrame:  # data.load_market on a first run with no network and no cache
        raise RuntimeError("load_market: required series 'spx' has no data from 1990-01-01")

    monkeypatch.setattr(common, "market", down)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception and not at.error and len(at.title) == 1  # the Overview needs no market data
    at.switch_page("views/portfolio.py").run()
    assert not at.exception
    assert any("Market data unavailable" in e.value and "'spx'" in e.value for e in at.error)
    assert not at.title  # no page ran
    at.switch_page("views/methodology.py").run()  # the written method needs no data
    assert not at.exception and at.error and at.title[0].value == "Methodology" and at.table
    assert [h.value for h in at.header][-1] == "Disclosures"


MAX_WORDS = 12  # a line of text on a page: read at a glance, or it belongs in a hover, a tab's table or an expander


def _long_lines(at: AppTest) -> list[str]:
    """The page's text over MAX_WORDS, less what sits in an expander (opened on purpose)."""
    tucked = {id(e) for x in at.expander for kind in (x.markdown, x.caption) for e in kind}
    text = [e.value for kind in (at.title, at.header, at.subheader, at.markdown, at.caption) for e in kind
            if id(e) not in tucked]
    text += [str(x) for t in at.table for x in t.value.to_numpy().ravel()]
    return [t for t in text if len(re.sub(r"\(http\S+\)|:\w+\[|[\]*#]", " ", t).split()) > MAX_WORDS]


def test_every_line_on_a_page_is_read_at_a_glance(patched):
    """Traders and portfolio managers read this: verdicts, numbers and short flags, no paragraphs."""
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception and _long_lines(at) == []
    for name in ("portfolio", "diagnostics", "stress_lab"):
        at = _seeded(name).run()
        assert not at.exception and _long_lines(at) == [], name
    at = _seeded("candidates").run()
    at.multiselect(key="picks").set_value(["universa_model", "gold", "cll_idx"]).run()
    at.button(key="evaluate").click().run()
    assert not at.exception and at.session_state["evaluated"] and _long_lines(at) == []
    at = _page("methodology").run()  # its disclosures are one list, a line each
    long = _long_lines(at)
    assert not at.exception and len(long) == 1 and all(len(line.split()) <= 20 for line in long[0].strip().splitlines())


def test_the_app_never_cites_a_book_or_an_author():
    """What a user can read: every string in the pages, the shared module and the charts, less docstrings, and every
    haven's name and note. Sources belong in METHODOLOGY.md."""
    cited = re.compile(r"\b(Spitznagel|Dao|AQR|Taleb|chapter|ch\. ?\d|addendum|textbook|the book|book's|cartoon|critic view|twins?)\b",
                       re.IGNORECASE)
    shown = [f"{c.name}: {c.note}" for c in CANDIDATES.values()]
    for path in (*APP.rglob("*.py"), Path(charts.__file__)):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = {id(n.body[0].value) for n in ast.walk(tree)
               if isinstance(n, ast.Module | ast.FunctionDef) and n.body and isinstance(n.body[0], ast.Expr)}
        shown += [n.value for n in ast.walk(tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc]
    assert len(shown) > 500 and [t for t in shown if cited.search(t)] == ["insurance cartoon"]  # a case-study table's key
