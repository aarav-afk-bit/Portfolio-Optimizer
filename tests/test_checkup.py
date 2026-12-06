import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import analytics as an
from portfolio_optimizer.checkup import BAD, GOOD, OK, THRESHOLDS, Check, grade, run_checks, score
from portfolio_optimizer.config import DEFAULT_PORTFOLIO, TRADING_DAYS
from portfolio_optimizer.data import demo_prices
from portfolio_optimizer.ui import checkup_card

TICKERS = list(DEFAULT_PORTFOLIO)


@pytest.fixture(scope="module")
def inputs():
    rets = an.daily_returns(demo_prices(TICKERS, start="2022-01-01", end="2026-09-30"))
    cov = an.ledoit_wolf_covariance(rets) * TRADING_DAYS
    mu = pd.Series([0.05, 0.10, 0.12, 0.20, 0.14], index=TICKERS)  # silver trails a 6.5% safe rate
    return mu, cov, rets


def test_grade_boundaries():
    assert grade("Biggest holding", 0.25) == GOOD
    assert grade("Biggest holding", 0.40) == OK
    assert grade("Biggest holding", 0.41) == BAD
    assert grade("Return for risk", 0.5) == GOOD
    assert grade("Return for risk", 0.2) == OK
    assert grade("Return for risk", 0.19) == BAD
    assert grade("Earning their keep", 0.0) == GOOD
    assert set(THRESHOLDS) == {"Biggest holding", "Biggest risk", "Return for risk", "Bad-day loss",
                               "Diversification", "Earning their keep"}


def test_score_scale():
    checks = [Check("x", 0, 0, GOOD, BAD, ""), Check("y", 0, 0, OK, GOOD, "")]
    assert score(checks, "now") == 75 and score(checks, "after") == 50
    assert score([]) == 0


def test_concentrated_vs_spread(inputs):
    mu, cov, rets = inputs
    all_in = pd.Series([0, 0, 0, 1.0, 0], index=TICKERS)
    spread = pd.Series(0.2, index=TICKERS)
    checks = {c.name: c for c in run_checks(all_in, spread, mu, cov, rets, 0.065)}
    big = checks["Biggest holding"]
    assert (big.now, big.after) == (pytest.approx(1.0), pytest.approx(0.2))
    assert (big.status_now, big.status_after) == (BAD, GOOD)
    assert "Hindustan Aeronautics is 100% of your money" in big.text
    assert checks["Biggest risk"].now == pytest.approx(1.0)
    assert checks["Diversification"].now == pytest.approx(1.0)  # one holding cancels nothing
    assert checks["Diversification"].after > 1.0
    keep = checks["Earning their keep"]
    assert (keep.now, keep.after) == (0, pytest.approx(0.2))  # silver at 20% after
    assert keep.status_after == BAD
    assert checks["Bad-day loss"].now == pytest.approx(an.historical_cvar(all_in.to_numpy(), rets))


def test_card_renders_every_check(inputs):
    mu, cov, rets = inputs
    w = pd.Series(np.full(5, 0.2), index=TICKERS)
    checks = run_checks(w, w, mu, cov, rets, 0.065)
    html = checkup_card(checks, score(checks), score(checks, "after"))
    assert html.count('class="ck-row"') == 6
    assert "Portfolio check-up" in html and "/100" in html
    assert all(c.status_now == c.status_after for c in checks)
