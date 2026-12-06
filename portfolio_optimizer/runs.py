"""Saved runs: keep the result of one set of settings and compare it with others.

Try max Sharpe with a 40% cap, then risk parity, then a 30% cap with a
turnover limit: each saved run keeps its settings, headline numbers and
target weights, so they can be laid side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import analytics as an
from .config import STRATEGIES
from .estimators import RETURN_MODELS
from .report import PortfolioReport, Settings

METRICS = ["Expected return", "Volatility", "Sharpe", "Worst-day loss", "Max drawdown", "Turnover", "Trades"]


@dataclass(frozen=True)
class SavedRun:
    name: str
    settings: str  # one-line summary of what was chosen
    metrics: dict[str, float]
    weights: dict[str, float]


def describe(s: Settings) -> str:
    """One line with the settings that change the answer, e.g. "Max Sharpe ratio · cap 40% · Black–Litterman"."""
    parts = [STRATEGIES.get(s.strategy, s.strategy), f"cap {s.max_weight:.0%}"]
    if s.min_weight:
        parts.append(f"floor {s.min_weight:.0%}")
    if s.class_cap:
        parts.append(f"{s.class_cap:.0%} per class")
    if s.max_turnover:
        parts.append(f"turnover ≤ {s.max_turnover:.0%}")
    if s.rebalance_intensity < 1:
        parts.append(f"{s.rebalance_intensity:.0%} of the way")
    parts.append(RETURN_MODELS.get(s.return_method, s.return_method).split(" (")[0])
    if s.views:
        parts.append(f"{len(s.views)} view{'s' if len(s.views) > 1 else ''}")
    if s.robust:
        parts.append("robust")
    return " · ".join(parts)


def _metrics(r: PortfolioReport, w: pd.Series, row: str) -> dict[str, float]:
    x = w.reindex(r.tickers).fillna(0).to_numpy()
    return {
        "Expected return": an.portfolio_return(x, r.mu),
        "Volatility": an.portfolio_volatility(x, r.cov_annual),
        "Sharpe": an.sharpe_ratio(x, r.mu, r.cov_annual, r.settings.risk_free_rate),
        "Worst-day loss": an.historical_cvar(x, r.returns),
        "Max drawdown": float(r.portfolio_stats.loc[row, "max_drawdown"]),
        "Turnover": float((w - r.current.weights).abs().sum() / 2),
    }


def snapshot(r: PortfolioReport, name: str) -> SavedRun:
    m = _metrics(r, r.target.weights, "Target")
    m["Trades"] = float(sum(x.action != "Hold" for x in r.recommendations))
    return SavedRun(name, describe(r.settings), m, {t: float(v) for t, v in r.target.weights.items()})


def current_mix(r: PortfolioReport) -> SavedRun:
    m = _metrics(r, r.current.weights, "Current")
    m["Trades"] = 0.0
    return SavedRun("Your current mix", "no trades", m, {t: float(v) for t, v in r.current.weights.items()})


def compare_frame(runs: list[SavedRun]) -> pd.DataFrame:
    df = pd.DataFrame([{"Run": x.name, "Settings": x.settings, **x.metrics} for x in runs]).set_index("Run")
    return df[["Settings"] + METRICS]


def weights_frame(runs: list[SavedRun]) -> pd.DataFrame:
    """Runs as rows, holdings as columns. A holding missing from a run (it was added later) shows 0."""
    return pd.DataFrame({x.name: x.weights for x in runs}).T.fillna(0.0)


def unique_name(name: str, taken) -> str:
    name, taken = name.strip() or "Run", set(taken)
    if name not in taken:
        return name
    k = 2
    while f"{name} ({k})" in taken:
        k += 1
    return f"{name} ({k})"
