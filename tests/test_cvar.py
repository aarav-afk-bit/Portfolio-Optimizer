"""Minimum-CVaR linear program: every kind of limit, checked against an independent cvxpy solve."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import analytics as an
from portfolio_optimizer.config import DEFAULT_PORTFOLIO
from portfolio_optimizer.data import clean_prices, demo_prices
from portfolio_optimizer.optimizer import Constraints, _min_cvar

TICKERS = list(DEFAULT_PORTFOLIO)
CLASSES = {"SILVERBETA.NS": "Metals", "GOLDETF.NS": "Metals", "HDFCSML250.NS": "India", "HAL.NS": "India",
           "MAFANG.NS": "US"}
CURRENT = pd.Series([0.10, 0.10, 0.05, 0.70, 0.05], index=TICKERS)


@pytest.fixture(scope="module")
def rets():
    return an.daily_returns(clean_prices(demo_prices(TICKERS, start="2019-01-01", end="2026-09-30")))


def _cvxpy_min_cvar(r, lo, hi, classes=None, cap=None, current=None, turnover=None):
    cp = pytest.importorskip("cvxpy")
    n = r.shape[1]
    w, alpha = cp.Variable(n), cp.Variable()
    cons = [cp.sum(w) == 1, w >= lo, w <= hi]
    for name in set((classes or {}).values()):
        cons.append(cp.sum(w[[i for i, t in enumerate(TICKERS) if classes[t] == name]]) <= cap)
    if turnover is not None:
        cons.append(cp.sum(cp.abs(w - current.to_numpy())) <= 2 * turnover)
    cp.Problem(cp.Minimize(alpha + cp.sum(cp.pos(-r @ w - alpha)) / (0.05 * len(r))), cons).solve()
    return w.value


@pytest.mark.parametrize("kw, ref", [
    (dict(max_weight=0.4), dict(lo=0, hi=0.4)),
    (dict(min_weight=0.05, max_weight=0.35), dict(lo=0.05, hi=0.35)),
    (dict(max_weight=0.5, asset_classes=CLASSES, class_cap=0.45), dict(lo=0, hi=0.5, classes=CLASSES, cap=0.45)),
    (dict(max_weight=0.6, current=CURRENT, max_turnover=0.25),
     dict(lo=0, hi=0.6, current=CURRENT, turnover=0.25)),
])
def test_matches_cvxpy_under_every_limit(rets, kw, ref):
    ours = _min_cvar(rets, TICKERS, Constraints(**kw))
    theirs = _cvxpy_min_cvar(rets.to_numpy(), **ref)
    assert an.historical_cvar(ours, rets) <= an.historical_cvar(theirs, rets) + 1e-7
    assert ours.sum() == pytest.approx(1)
    assert ours.max() <= kw["max_weight"] + 1e-9
    if "max_turnover" in kw:
        assert np.abs(ours - CURRENT.to_numpy()).sum() / 2 <= kw["max_turnover"] + 1e-7


def test_impossible_limits_raise(rets):
    with pytest.raises(ValueError, match="tail-risk"):
        _min_cvar(rets, TICKERS, Constraints(max_weight=0.6, asset_classes=CLASSES, class_cap=0.2))
