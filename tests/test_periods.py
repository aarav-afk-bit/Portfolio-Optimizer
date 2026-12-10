import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.charts import yearly_heatmap
from portfolio_optimizer.periods import calendar_returns, wins, year_labels


def _daily(start, end, rate):
    idx = pd.bdate_range(start, end)
    return pd.Series(rate, index=idx)


def test_calendar_returns_compound_within_each_year():
    a = _daily("2023-01-02", "2025-12-31", 0.001)
    df = pd.DataFrame({"A": a, "B": -a})
    yearly = calendar_returns(df)
    assert list(yearly.index) == [2023, 2024, 2025]
    days_2024 = (a.index.year == 2024).sum()
    assert yearly.loc[2024, "A"] == pytest.approx(1.001 ** days_2024 - 1)
    assert yearly.loc[2024, "B"] == pytest.approx(0.999 ** days_2024 - 1)


def test_missing_years_stay_empty():
    df = pd.DataFrame({"A": _daily("2023-01-02", "2024-12-31", 0.001)})
    df["B"] = np.where(df.index.year == 2024, 0.002, np.nan)
    yearly = calendar_returns(df)
    assert np.isnan(yearly.loc[2023, "B"]) and yearly.loc[2024, "B"] > 0


def test_partial_years_are_labelled():
    idx = pd.bdate_range("2024-04-26", "2026-12-04")
    assert year_labels(idx) == {2024: "2024 (from 26 Apr)", 2025: "2025", 2026: "2026 (to 4 Dec)"}
    assert year_labels(pd.bdate_range("2026-03-02", "2026-06-30")) == {2026: "2026 (2 Mar – 30 Jun)"}


def test_wins_counts_shared_years_only():
    t = pd.DataFrame({"a": [0.1, -0.1, 0.2, np.nan], "b": [0.0, 0.0, 0.3, 0.1]}, index=[2022, 2023, 2024, 2025])
    assert wins(t, "a", "b") == (1, 3)


def test_heatmap_puts_every_cell_on_the_grid():
    idx = pd.bdate_range("2024-04-26", "2026-12-04")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0, 0.01, (len(idx), 3)), index=idx, columns=list("ABC"))
    fig = yearly_heatmap(calendar_returns(df), year_labels(idx))
    # Numeric positions with year tick labels (a "2025" category would be read as position 2025).
    assert list(fig.data[0].x) == [0, 1, 2]
    assert list(fig.layout.xaxis.ticktext) == ["2024 (from 26 Apr)", "2025", "2026 (to 4 Dec)"]
    assert {(a.x, a.y) for a in fig.layout.annotations} == {(j, i) for i in range(3) for j in range(3)}
