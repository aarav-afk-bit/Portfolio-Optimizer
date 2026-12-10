import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import movers


def _prices(n=300, end="2026-03-31"):
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"A": np.linspace(100, 200, n), "B": np.linspace(50, 40, n)}, index=idx)


def test_period_start_counts_trading_days():
    p = _prices()
    assert movers.period_start(p.index, "1M") == p.index[-22]
    assert movers.period_start(p.index, "1Y") == p.index[-253]


def test_period_start_none_when_history_too_short():
    p = _prices(n=30)
    assert movers.period_start(p.index, "3M") is None


def test_ytd_starts_from_last_close_of_previous_year():
    p = _prices()
    start = movers.period_start(p.index, "YTD")
    assert start == p.index[p.index.year == 2025][-1]


def test_ytd_none_without_previous_year():
    p = _prices(n=40, end="2026-03-31")
    assert movers.period_start(p.index, "YTD") is None


def test_moves_math():
    p = _prices()
    m = movers.moves(p, {"A": 10, "B": 4, "ZZZ": 5}, "3M")
    p0, p1 = p.iloc[-64], p.iloc[-1]
    assert m.start == p.index[-64] and m.end == p.index[-1]
    assert m.table.loc["A", "Change"] == pytest.approx(10 * (p1["A"] - p0["A"]))
    assert m.table.loc["B", "Return"] == pytest.approx(p1["B"] / p0["B"] - 1)
    assert m.start_value == pytest.approx(10 * p0["A"] + 4 * p0["B"])
    assert m.change == pytest.approx(m.table["Change"].sum())
    assert m.pct == pytest.approx(m.change / m.start_value)
    assert list(m.table.index) == ["B", "A"]  # sorted, biggest loss first


def test_moves_zero_start_value():
    p = _prices()
    m = movers.moves(p, {}, "1M")
    assert m.change == 0 and m.pct == 0.0
