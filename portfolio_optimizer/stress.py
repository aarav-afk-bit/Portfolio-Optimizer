"""Stress tests: how the current and target mixes hold up when markets fall.

Two views, both from your own price history:

* ``worst_stretches`` replays the deepest peak-to-trough falls in the
  history and reports what every mix lost over the same dates.
* ``market_fall`` estimates the hit from a hypothetical market fall using
  each holding's *downside beta*: how much it moved on the days the market
  fell. Ordinary beta mixes calm up-days with down-days and understates how
  much holdings fall together in a sell-off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Stretch:
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovered: pd.Timestamp | None  # first day the anchor mix regained its peak, None if it hasn't yet
    moves: dict[str, float]  # mix name -> total return from peak to trough

    @property
    def days(self) -> int:
        return int((self.trough - self.peak).days)


def _window_return(daily: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Compounded return of ``daily`` from the close of ``start`` to the close of ``end``."""
    r = daily.loc[start:end].iloc[1:]
    return float((1 + r).prod() - 1)


def worst_stretches(mixes: dict[str, pd.Series], anchor: str, n: int = 3,
                    min_fall: float = 0.05) -> list[Stretch]:
    """The ``n`` deepest non-overlapping falls of ``mixes[anchor]`` (daily returns), worst first.

    Each stretch runs from a peak to the lowest close before the anchor got back to that peak, and
    reports every mix's return over those same dates. Falls shallower than ``min_fall`` are skipped.
    """
    daily = pd.DataFrame(mixes).dropna()
    wealth = (1 + daily[anchor]).cumprod()
    free = pd.Series(True, index=wealth.index)
    out: list[Stretch] = []
    while len(out) < n:
        w = wealth[free]
        if len(w) < 2:
            break
        # Drawdown within the still-unused dates: each block of free dates is its own history.
        block = (~free).cumsum()[free]
        dd = w / w.groupby(block).cummax() - 1
        trough = dd.idxmin()
        if -dd[trough] < min_fall:
            break
        before = w[(block == block[trough]) & (w.index <= trough)]
        peak = before.idxmax()
        after = wealth.loc[trough:]
        back = after[after >= wealth[peak]]
        recovered = back.index[0] if len(back) else None
        free.loc[peak:(recovered if recovered is not None else wealth.index[-1])] = False
        out.append(Stretch(peak, trough, recovered,
                           {name: _window_return(daily[name], peak, trough) for name in daily}))
    return out


def downside_betas(returns: pd.DataFrame, market: pd.Series) -> pd.Series:
    """Each column's beta to ``market`` measured on the days the market fell."""
    data = pd.concat([returns, market.rename("_market")], axis=1, join="inner").dropna()
    down = data[data["_market"] < 0]
    if len(down) < 20 or down["_market"].var() == 0:
        return pd.Series(np.nan, index=returns.columns)
    m = down["_market"] - down["_market"].mean()
    x = down[returns.columns].sub(down[returns.columns].mean())
    return x.mul(m, axis=0).sum() / (m ** 2).sum()


def market_fall(weights: dict[str, pd.Series], betas: pd.Series, fall: float) -> dict[str, float]:
    """Estimated return of each mix if the market moves by ``fall`` (e.g. -0.2), via downside betas.

    Holdings are floored at a total loss: a beta of 3 in a 40% fall is still at most -100%.
    """
    moves = (betas.fillna(0) * fall).clip(lower=-1.0)
    return {name: float((w.reindex(moves.index).fillna(0) * moves).sum()) for name, w in weights.items()}
