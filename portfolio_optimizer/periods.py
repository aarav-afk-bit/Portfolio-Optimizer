"""Calendar-year returns: how each strategy and holding did year by year.

Totals over a whole backtest hide whether a strategy won steadily or in one
lucky year. A year-by-year table shows both.
"""

from __future__ import annotations

import pandas as pd


def calendar_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Compounded return per calendar year. Rows are years, columns the input series.

    A year where a series has no data is NaN. The first and last years are usually partial: see
    ``year_labels``.
    """
    daily = daily.sort_index()
    growth = (1 + daily).groupby(daily.index.year).prod(min_count=1)
    return growth - 1


def year_labels(index: pd.DatetimeIndex) -> dict[int, str]:
    """Column labels per year, marking partial years: "2022 (from 3 Mar)", "2026 (to 5 Dec)"."""
    index = index.sort_values()
    out = {}
    for year, days in pd.Series(index, index=index).groupby(index.year):
        first, last = days.iloc[0], days.iloc[-1]
        late_start, early_end = first > pd.Timestamp(year, 1, 10), last < pd.Timestamp(year, 12, 20)
        label = str(year)
        if late_start and early_end:
            label += f" ({first:%-d %b} – {last:%-d %b})"
        elif late_start:
            label += f" (from {first:%-d %b})"
        elif early_end:
            label += f" (to {last:%-d %b})"
        out[int(year)] = label
    return out


def wins(table: pd.DataFrame, a: str, b: str) -> tuple[int, int]:
    """Years where ``a`` beat ``b``, out of the years both have data."""
    both = table[[a, b]].dropna()
    return int((both[a] > both[b]).sum()), len(both)
