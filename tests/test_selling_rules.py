"""Tests for scripts/selling_rules.py: the volatility estimated from an index's own moves (close to the one it is fitted to,
nothing after 2007 in the fit) and one market's row on a made-up index that falls 35% and rebounds, twice (selling the puts
in fifths on the way down keeps part of what never selling early gives back; calm years cost the same), and a market that
closes for the year on 30 December (its last year still counts).

Why: METHODOLOGY 5.11 takes its evidence for the selling rule from this script. Its main() (network) is not run here.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("selling_rules", ROOT / "scripts" / "selling_rules.py")
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)


def test_estimated_volatility_tracks_the_index_it_is_fitted_to_and_never_sees_later_years():
    days = pd.bdate_range("1985-01-01", "2012-12-31")
    vol = 0.10 + 0.15 * (np.sin(np.arange(len(days)) / 400) + 1)  # 10% to 40% a year, a cycle of ten years
    close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, vol / np.sqrt(252)))), days)
    vix = pd.Series(100 * vol, days)
    est = sr.vol_model(close, vix)(close)
    assert np.abs(np.log(est / vix)).loc["1990":].median() < 0.12
    later = sr.vol_model(close, vix.where(days <= "2007-12-31", 90.0))(close)
    pd.testing.assert_series_equal(later, est)


def test_a_market_closed_on_the_last_days_of_december_keeps_its_last_year():
    # Tokyo and Frankfurt end the year on the 30th: without a close on the 31st the whole of 2025 would not count
    days = pd.bdate_range("2023-01-02", "2025-12-30")
    c = sr.closes(pd.Series(np.linspace(100, 130, len(days)), days))
    assert (c.index[-1], c.iloc[-1], len(c)) == (pd.Timestamp("2025-12-31"), 130, len(days) + 1)
    assert sr.metrics.full_year_returns(c).index.tolist() == [2024, 2025]
    pd.testing.assert_series_equal(sr.closes(c), c)  # one that trades on the 31st stays as it is
    c["2024-03-01"], c["2024-03-04"] = 0, np.nan  # what the free data hold for a day without a price
    assert len(sr.closes(c)) == len(c) - 2


def test_a_market_that_crashes_and_rebounds_keeps_more_when_puts_are_sold_on_the_way_down(monkeypatch):
    days = pd.bdate_range("2000-01-03", "2007-12-31")
    r = np.full(len(days), 0.0003)
    for crash in ("2002-03-20", "2006-09-11"):
        i = days.get_loc(crash)
        r[i : i + 15], r[i + 15 : i + 30] = np.log(0.65) / 15, -np.log(0.65) / 15
    close = pd.Series(100 * np.exp(np.cumsum(r)), days)
    vix = pd.Series(np.where(np.abs(r) > 0.01, 60.0, 15.0), days)
    curve = pd.DataFrame({"vix": [10.0, 80.0]} | {k: [11.0, 70.0] for k in sr.PILLARS})
    row = sr.score("made up", sr.panel(close, vix, curve=curve))
    assert list(row) == ["market", "years", *sr.RULES, "gain", "gain to 2007", "gain since 2008",
                         "without 1987, 2008, 2020"]
    assert row["years"] == "2001-2007" and row["gain"] == pytest.approx(row["in fifths"] - row["never early"])
    assert row["in fifths"] > row["never early"] + 20 and row["gain to 2007"] == pytest.approx(row["gain"])
    assert np.isnan(row["gain since 2008"]) and row["without 1987, 2008, 2020"] == pytest.approx(row["gain"])
    monkeypatch.setattr(sr, "BIG", (2002, 2006))  # its own two crashes: without them the rule has nothing to gain
    assert abs(sr.score("made up", sr.panel(close, vix, curve=curve))["without 1987, 2008, 2020"]) < 1
