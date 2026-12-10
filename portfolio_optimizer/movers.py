"""What moved your portfolio: each holding's gain or loss over a recent period.

Uses today's quantities throughout, so it answers "with what I hold now, what
made and lost money over the last month / quarter / year?". Trades made
during the period are not known, so this is not your exact realised P&L.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PERIODS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "YTD": None}
PERIOD_NAMES = {"1M": "last month", "3M": "last 3 months", "6M": "last 6 months", "1Y": "last year",
                "YTD": "this year so far"}


@dataclass
class Moves:
    start: pd.Timestamp
    end: pd.Timestamp
    table: pd.DataFrame  # per holding: start/end price, return, value change
    start_value: float
    change: float

    @property
    def pct(self) -> float:
        return self.change / self.start_value if self.start_value else 0.0


def period_start(index: pd.DatetimeIndex, period: str) -> pd.Timestamp | None:
    """The close the period is measured from, or None when the history is too short.

    "YTD" starts from the last close of the previous year.
    """
    if period == "YTD":
        before = index[index.year < index[-1].year]
        return before[-1] if len(before) else None
    days = PERIODS[period]
    return index[-1 - days] if len(index) > days else None


def moves(prices: pd.DataFrame, qty: dict[str, float], period: str) -> Moves | None:
    start = period_start(prices.index, period)
    if start is None:
        return None
    p0, p1 = prices.loc[start], prices.iloc[-1]
    q = pd.Series(qty, dtype=float).reindex(prices.columns).fillna(0)
    change = q * (p1 - p0)
    start_value = float((q * p0).sum())
    table = pd.DataFrame({"Price then": p0, "Price now": p1, "Return": p1 / p0 - 1, "Change": change})
    return Moves(start, prices.index[-1], table.sort_values("Change"), start_value, float(change.sum()))
