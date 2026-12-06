import pytest

from portfolio_optimizer.config import DEFAULT_PORTFOLIO
from portfolio_optimizer.data import demo_prices
from portfolio_optimizer.estimators import View
from portfolio_optimizer.report import Settings, analyze
from portfolio_optimizer.runs import compare_frame, current_mix, describe, snapshot, unique_name, weights_frame

TICKERS = list(DEFAULT_PORTFOLIO)


@pytest.fixture(scope="module")
def reports():
    prices = demo_prices(TICKERS, start="2022-01-01", end="2026-09-30")
    fast = dict(robust=False, run_backtest=False)
    return (analyze(DEFAULT_PORTFOLIO, prices, Settings(**fast)),
            analyze(DEFAULT_PORTFOLIO, prices, Settings(strategy="min_volatility", max_weight=0.3, **fast)))


def test_describe_lists_what_changes_the_answer():
    assert describe(Settings()) == "Max Sharpe ratio · cap 40% · Black–Litterman · robust"
    s = Settings(strategy="hrp", max_weight=0.3, min_weight=0.05, class_cap=0.5, max_turnover=0.2,
                 rebalance_intensity=0.5, return_method="historical", robust=False,
                 views=(View("HAL.NS", 0.15, 0.6),))
    assert describe(s) == ("Hierarchical risk parity · cap 30% · floor 5% · 50% per class · turnover ≤ 20% · "
                           "50% of the way · Historical average · 1 view")


def test_snapshot_matches_report(reports):
    r, _ = reports
    run = snapshot(r, "A")
    assert run.metrics["Expected return"] == pytest.approx(r.target.expected_return)
    assert run.metrics["Volatility"] == pytest.approx(r.target.volatility)
    assert run.metrics["Sharpe"] == pytest.approx(r.target.sharpe)
    assert run.metrics["Max drawdown"] == pytest.approx(r.portfolio_stats.loc["Target", "max_drawdown"])
    assert run.metrics["Trades"] == sum(x.action != "Hold" for x in r.recommendations)
    assert sum(run.weights.values()) == pytest.approx(1)
    now = current_mix(r)
    assert now.metrics["Turnover"] == 0 and now.metrics["Trades"] == 0
    assert now.metrics["Sharpe"] == pytest.approx(r.current.sharpe)


def test_frames_line_up_runs(reports):
    a, b = (snapshot(r, n) for r, n in zip(reports, "AB"))
    table = compare_frame([a, b])
    assert list(table.index) == ["A", "B"]
    assert table.loc["B", "Volatility"] < table.loc["A", "Volatility"]  # min-vol is smoother
    w = weights_frame([a, b])
    assert w.loc["B"].max() <= 0.3 + 1e-6
    # A holding that only one run has shows as 0 in the other.
    c = a.__class__("C", "", a.metrics, {**a.weights, "NEW.NS": 0.0})
    assert weights_frame([b, c]).loc["B", "NEW.NS"] == 0


def test_unique_name():
    assert unique_name("Run 1", ["Run 2"]) == "Run 1"
    assert unique_name("Run 1", ["Run 1", "Run 1 (2)"]) == "Run 1 (3)"
    assert unique_name("  ", []) == "Run"
