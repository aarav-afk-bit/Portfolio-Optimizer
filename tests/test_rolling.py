import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import analytics as an
from portfolio_optimizer.config import TRADING_DAYS


def _rets(n=600, seed=0):
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.01, (n, 3)), index=idx, columns=list("ABC"))


def test_rolling_volatility_matches_window_std():
    r = _rets()
    vol = an.rolling_volatility(r["A"], 63)
    assert vol.iloc[:62].isna().all()
    assert vol.iloc[-1] == pytest.approx(r["A"].iloc[-63:].std() * np.sqrt(TRADING_DAYS))


def test_rolling_volatility_sees_a_calm_then_stormy_market():
    idx = pd.bdate_range("2023-01-02", periods=400)
    rng = np.random.default_rng(1)
    daily = pd.Series(np.r_[rng.normal(0, 0.005, 200), rng.normal(0, 0.02, 200)], index=idx)
    vol = an.rolling_volatility(daily, 63)
    assert vol.iloc[150] < 0.12 < 0.25 < vol.iloc[-1]
    assert an.percentile_of_last(vol) > 0.8


def test_average_correlation_matches_pairwise_mean():
    r = _rets()
    avg = an.rolling_avg_correlation(r, 63)
    window = r.iloc[-63:].corr().to_numpy()
    assert avg.iloc[-1] == pytest.approx(np.mean([window[0, 1], window[0, 2], window[1, 2]]))
    assert avg.iloc[:62].isna().all()


def test_average_correlation_rises_when_holdings_move_together():
    r = _rets(400)
    common = np.random.default_rng(2).normal(0, 0.01, 400)
    r.iloc[200:] = r.iloc[200:].to_numpy() * 0.2 + common[200:, None]
    avg = an.rolling_avg_correlation(r, 63)
    assert abs(avg.iloc[150]) < 0.3 and avg.iloc[-1] > 0.8


def test_single_holding_has_no_correlation():
    assert an.rolling_avg_correlation(_rets()[["A"]]).isna().all()


def test_percentile_of_last():
    assert an.percentile_of_last(pd.Series([1, 2, 3, 4])) == 1.0
    assert an.percentile_of_last(pd.Series([4, 3, 2, 1, np.nan])) == 0.25
