import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import analytics as an
from portfolio_optimizer.config import DEFAULT_PORTFOLIO
from portfolio_optimizer.data import demo_prices
from portfolio_optimizer.stress import downside_betas, market_fall, worst_stretches

TICKERS = list(DEFAULT_PORTFOLIO)


def _series(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_worst_stretches_finds_known_falls_worst_first():
    # Wealth path: up, fall 30%, recover, small 10% dip, recover.
    wealth = np.concatenate([np.linspace(100, 120, 20), np.linspace(120, 84, 15), np.linspace(84, 130, 30),
                             np.linspace(130, 117, 10), np.linspace(117, 140, 10)])
    daily = _series(wealth).pct_change().fillna(0)
    out = worst_stretches({"Current": daily, "Half": daily / 2}, "Current", n=3)
    assert len(out) == 2  # the third-deepest fall is under the 5% floor
    first, second = out
    assert first.moves["Current"] == pytest.approx(-0.30, abs=1e-9)
    assert first.peak == daily.index[19] and first.trough == daily.index[34]
    assert first.recovered is not None and first.recovered > first.trough
    assert second.moves["Current"] == pytest.approx(-0.10, abs=1e-9)
    assert second.peak > first.recovered  # stretches never overlap
    # Every mix is measured over the anchor's dates; halving daily returns roughly halves the fall.
    assert -0.17 < first.moves["Half"] < -0.13


def test_unrecovered_fall_has_no_recovery_date():
    daily = _series(np.concatenate([np.linspace(100, 110, 10), np.linspace(110, 80, 10)])).pct_change().fillna(0)
    (s,) = worst_stretches({"Current": daily}, "Current")
    assert s.recovered is None and s.moves["Current"] == pytest.approx(80 / 110 - 1)


def test_no_stretch_when_prices_only_rise():
    assert worst_stretches({"Current": _series(np.full(50, 0.001))}, "Current") == []


def test_downside_beta_recovers_known_slopes():
    rng = np.random.default_rng(0)
    m = _series(rng.normal(0, 0.01, 1500))
    rets = pd.DataFrame({"twice": 2 * m + rng.normal(0, 0.001, 1500), "hedge": -0.5 * m, "flat": 0 * m})
    b = downside_betas(rets, m)
    assert b["twice"] == pytest.approx(2, abs=0.05)
    assert b["hedge"] == pytest.approx(-0.5, abs=1e-9)
    assert b["flat"] == pytest.approx(0, abs=1e-9)


def test_market_fall_is_weighted_and_floored():
    betas = pd.Series({"A": 1.0, "B": 3.0, "C": np.nan})
    out = market_fall({"mix": pd.Series({"A": 0.5, "B": 0.5}), "all C": pd.Series({"C": 1.0})}, betas, -0.4)
    assert out["mix"] == pytest.approx(0.5 * -0.4 + 0.5 * -1.0)  # B's -120% is floored at -100%
    assert out["all C"] == 0.0  # unknown beta contributes nothing


def test_on_demo_portfolio():
    prices = demo_prices(TICKERS + ["^NSEI"], start="2022-01-01", end="2026-09-30")
    rets = an.daily_returns(prices)
    w = pd.Series(1 / len(TICKERS), index=TICKERS)
    mixes = {"Current": rets[TICKERS] @ w, "Nifty 50": rets["^NSEI"]}
    out = worst_stretches(mixes, "Nifty 50")
    assert 1 <= len(out) <= 3
    assert all(s.moves["Nifty 50"] <= -0.05 for s in out)
    assert [s.moves["Nifty 50"] for s in out] == sorted(s.moves["Nifty 50"] for s in out)
    b = downside_betas(rets[TICKERS], rets["^NSEI"])
    # Equity holdings track the market more than precious metals do.
    assert b["HDFCSML250.NS"] > b["GOLDETF.NS"]
