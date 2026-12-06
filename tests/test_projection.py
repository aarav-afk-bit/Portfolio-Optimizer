import numpy as np
import pytest

from portfolio_optimizer.projection import project


def test_no_volatility_compounds_exactly():
    p = project(100_000, 0.12, 0.0, years=5)
    assert p.bands["p50"].iloc[-1] == pytest.approx(100_000 * np.exp(0.12 * 5))
    assert (p.bands["p10"] == p.bands["p90"]).all()
    assert p.chance_of(100_000 * np.exp(0.6) - 1) == 1.0


def test_mean_path_grows_at_expected_return():
    p = project(1.0, 0.10, 0.20, years=10, n_paths=40_000)
    assert p.final.mean() == pytest.approx(np.exp(1.0), rel=0.03)
    # Volatility drags the median below the mean.
    assert p.bands["p50"].iloc[-1] < p.final.mean()
    assert (p.bands["p10"] <= p.bands["p50"]).all() and (p.bands["p50"] <= p.bands["p90"]).all()


def test_monthly_top_ups_and_contributed():
    p = project(0.0, 0.0, 0.0, years=2, monthly=1_000)
    assert p.bands["p50"].iloc[-1] == pytest.approx(24_000)
    assert p.contributed == pytest.approx(24_000)
    assert len(p.bands) == 25  # month 0 to month 24


def test_inflation_shows_todays_money():
    p = project(100.0, 0.05, 0.0, years=10, inflation=0.05)
    assert p.bands["p50"].iloc[-1] == pytest.approx(100 * np.exp(0.5) / 1.05 ** 10)
    q = project(0.0, 0.0, 0.0, years=1, monthly=100, inflation=0.12)
    # Each top-up counts at its value when paid in; cash earning 0% loses value after that.
    assert q.bands["p50"].iloc[-1] < q.contributed < 1_200


def test_same_seed_same_luck_for_both_mixes():
    safe = project(1.0, 0.08, 0.10, years=5)
    risky = project(1.0, 0.08, 0.30, years=5)
    assert risky.bands["p90"].iloc[-1] > safe.bands["p90"].iloc[-1]
    assert risky.bands["p10"].iloc[-1] < safe.bands["p10"].iloc[-1]
    assert project(1.0, 0.08, 0.10, years=5).final == pytest.approx(safe.final)
